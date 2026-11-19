"""Selection contracts independent of serialized Qwen positions."""

from dataclasses import replace
from types import MethodType

import pytest
import torch

from models.crs_pointercad.candidates import CandidateBank
from models.crs_pointercad.contracts import (
    CandidateEntry,
    ExecutionState,
    ExternalKey,
    PointerType,
)
from models.crs_pointercad.model import CRSExpandedPointerCAD
from models.crs_pointercad.selection import (
    SelectionState,
    selection_role,
    teacher_order,
    teacher_masks,
    remaining_set_loss,
)


def bank(kind="EDGE", n=4):
    return CandidateBank.build(
        PointerType("PTR_" + kind),
        [
            CandidateEntry(ExternalKey(str(i)), {}, torch.eye(128)[i], {})
            for i in range(n)
        ],
    )


def specs(op="FilletFeature", n=3):
    return [
        dict(
            position=i * 2 + 2,
            feedback_position=i * 2 + 3,
            pointer_type=PointerType.EDGE,
            target_index=i,
            selection_role=selection_role(op, f"edges[{i}]", "EDGE"),
        )
        for i in range(n)
    ]


@pytest.mark.parametrize("op", ["FilletFeature", "ChamferFeature", "<sf>", "<sc>"])
def test_unique_list_identity_and_storage_permutation(op):
    b, state = bank(), SelectionState()
    role = selection_role(op, "edges[0]", "EDGE")
    state.observe(b, role, 0, enforce=True)
    scores, valid = state.mask_scores(torch.tensor([9.0, 2.0, 1.0, 0.0]), b, role)
    assert scores.argmax() == 1 and valid.tolist() == [False, True, True, True]
    moved = b.permute_storage([1, 0, 3, 2])
    assert state.valid_mask(moved, role).tolist() == [True, False, True, True]
    assert state.selected_rows[role.scope] == [0]
    with pytest.raises(ValueError, match="duplicate"):
        state.observe(b, role, 0, enforce=True)
    assert state.valid_mask(b, replace(role, list_id="another")).all()
    assert state.valid_mask(b, replace(role, action_id=1)).all()


def test_pairs_repeated_faces_boolean_roles_single_ordered():
    state, b = SelectionState(), bank("FACE")
    for i, index in enumerate([0, 0, 1]):
        role = selection_role(
            "ChamferFeature",
            f"input_entities.edge_sides[{i}].distance_one_face",
            "FACE",
        )
        assert role.semantics == "paired" and role.unit_id == i
        assert state.valid_mask(b, role).all()
        state.observe(b, role, index, enforce=True)
    edge_bank = bank("EDGE")
    edge_role = selection_role(
        "ChamferFeature", "input_entities.edge_sides[0].edge", "EDGE"
    )
    assert edge_role.semantics == "paired" and edge_role.unique
    state.observe(edge_bank, edge_role, 0, enforce=True)
    assert not state.valid_mask(edge_bank, edge_role)[0]
    face_bank = bank("FACE")
    face_role = selection_role(
        "ChamferFeature", "input_entities.edge_sides[0].distance_one_face", "FACE"
    )
    assert not face_role.unique
    state.observe(face_bank, face_role, 0, enforce=True)
    assert state.valid_mask(face_bank, face_role)[0]
    b = bank("BODY")
    target = selection_role("<sbool>", "target_bodies[0]", "BODY")
    tool = selection_role("<sbool>", "tool_bodies[0]", "BODY")
    state.observe(b, target, 0, enforce=True)
    assert not state.valid_mask(b, target)[0] and state.valid_mask(b, tool).all()
    assert not target.unordered and not tool.unordered
    assert state.valid_mask(
        b, selection_role("SplitFeature", "input_body", "BODY")
    ).all()
    assert not selection_role("SweepFeature", "path[0]", "EDGE").unique


def test_remaining_targets_and_future_does_not_enter_mask():
    b, ss = bank(), specs()
    valid, positive, multi = teacher_masks(
        ss, [b] * 3, no_repeat=True, remaining_set=True
    )
    assert [p.nonzero().flatten().tolist() for p in positive] == [
        [0, 1, 2],
        [1, 2],
        [2],
    ]
    assert [v.nonzero().flatten().tolist() for v in valid] == [
        [0, 1, 2, 3],
        [1, 2, 3],
        [2, 3],
    ]
    changed = [dict(s) for s in ss]
    changed[2]["target_index"] = 3
    new, _, _ = teacher_masks(changed, [b] * 3, no_repeat=True, remaining_set=True)
    assert all(torch.equal(a, c) for a, c in zip(valid, new))
    state = SelectionState()
    for s, v in zip(ss, valid):
        assert torch.equal(state.valid_mask(b, s["selection_role"]), v)
        state.observe(b, s["selection_role"], s["target_index"])
    assert all(multi)


def test_random_order_never_breaks_pairs_roles_or_positions():
    ss = specs(n=4)
    pairs = [
        dict(
            s,
            selection_role=selection_role(
                "Chamfer",
                f"input_entities.edge_sides[{i // 2}]."
                + ("edge" if i % 2 == 0 else "distance_one_face"),
                "EDGE" if i % 2 == 0 else "FACE",
            ),
        )
        for i, s in enumerate(ss)
    ]
    shuffled = teacher_order(
        ss + pairs, randomize=True, generator=torch.Generator().manual_seed(9)
    )
    assert [s["target_index"] for s in shuffled[:4]] != list(range(4))
    assert sorted(s["target_index"] for s in shuffled[:4]) == list(range(4))
    assert shuffled[4:] == pairs
    assert [s["position"] for s in shuffled] == [s["position"] for s in ss + pairs]


@pytest.mark.parametrize("n", [4, 20445])
def test_loss_balanced_finite_masked_gradient(n):
    x = torch.zeros(n, requires_grad=True)
    pos = torch.zeros(n, dtype=torch.bool)
    pos[1:3] = True
    valid = torch.ones(n, dtype=torch.bool)
    valid[0] = False
    loss, _ = remaining_set_loss(
        [x.masked_fill(~valid, -torch.inf)], [pos], [valid], [True]
    )
    assert float(loss) == pytest.approx(0.69314718)
    loss.backward()
    assert x.grad[0] == 0
    assert float(x.grad[pos].sum()) == pytest.approx(-0.25)
    assert float(x.grad[valid & ~pos].sum()) == pytest.approx(0.25)


def tiny():
    torch.manual_seed(12)
    model = CRSExpandedPointerCAD(
        hidden_dim=16, vocab_size=64, use_native_brep=False, pointer_no_repeat=True
    ).eval()
    b = bank()
    model.candidate_view = MethodType(lambda self, *a, **kw: b, model)
    return model


def test_actual_forward_prefix_mask_and_predicted_feedback():
    model, state, ss = tiny(), ExecutionState(), specs()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    output = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[state],
        pointer_specs=[ss],
    )
    assert [
        torch.isneginf(x).nonzero().flatten().tolist() for x in output.pointer_logits
    ] == [[], [0], [0, 1]]
    changed = [dict(s) for s in ss]
    changed[-1]["target_index"] = 3
    other = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[state],
        pointer_specs=[changed],
    )
    for x, y in zip(output.pointer_logits, other.pointer_logits):
        torch.testing.assert_close(x, y)
    calls = []
    original = model.feedback_for
    model.feedback_for = MethodType(
        lambda self, kind, b, i: (calls.append(i), original(kind, b, i))[1], model
    )
    picked, scores = model.inference_pointer_decode(
        ids,
        torch.ones_like(ids),
        state,
        [s["position"] for s in ss],
        [s["pointer_type"] for s in ss],
        feedback_positions=[s["feedback_position"] for s in ss],
        selection_roles=[s["selection_role"] for s in ss],
        return_logits=True,
    )
    assert len({v[2] for v in picked}) == 3
    assert calls == [v[1] for v in picked]
    for i, score in enumerate(scores):
        assert torch.isneginf(score).sum() == i


def test_real_b3_source_maps_and_position_remap():
    from tests.test_pointer_v06_consumer import fixture_supervision

    r = fixture_supervision()
    boundary = r["command"]["action_boundaries"][-1]
    op = r["command"]["tokens"][boundary["start"]]
    rows = [p for p in r["pointer_targets"] if p["action_index"] == 16]
    roles = [selection_role(op, p["field"], p["kind"], 16) for p in rows]
    assert roles and all(role.unordered for role in roles)
    assert len({role.scope for role in roles}) == 1
    # Arbitrary Sketch v2 position shift has no effect on semantic identity.
    assert roles == [
        selection_role(op, p["field"], p["kind"], 16)
        for p in [dict(p, position=p["position"] + 234) for p in rows]
    ]


def test_real_cross_source_roles():
    import json
    from pathlib import Path
    from models.crs_pointercad.brep_bridge import FrozenCandidateKey

    rows = json.loads(
        (
            Path(__file__).parent / "fixtures/pointer_selection_cross_source.json"
        ).read_text()
    )
    assert {r["source"] for r in rows} == {"CadQuarry", "CADEvolve"}
    for row in rows:
        banks = []
        ss = []
        for p in row["pointers"]:
            keys = row["banks"][str(p["candidate_bank"])]
            b = CandidateBank.build(
                PointerType("PTR_" + p["kind"]),
                [
                    CandidateEntry(FrozenCandidateKey.from_dict(k), {}, None, {})
                    for k in keys
                ],
            )
            assert b.index_to_external(
                p["target_index"]
            ) == FrozenCandidateKey.from_dict(p["target_candidate"])
            banks.append(b)
            ss.append(
                dict(
                    target_index=p["target_index"],
                    selection_role=selection_role(
                        row["operation"], p["field"], p["kind"], row["action"]
                    ),
                )
            )
        valid, pos, multi = teacher_masks(ss, banks, no_repeat=True, remaining_set=True)
        assert all(bool((p & v).any()) for p, v in zip(pos, valid))


def test_existing_gnn_alignment_feedback_and_gradient():
    from tests.test_pointer_v06_consumer import SMOKE_SELECTION
    from models.crs_pointercad.native_v06 import (
        CertifiedPointerV06Corpus,
        load_v06_selection,
    )

    if not SMOKE_SELECTION.is_file():
        pytest.skip("certified Native fixture not installed")
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    corpus = CertifiedPointerV06Corpus(
        load_v06_selection(SMOKE_SELECTION), split="train"
    )
    try:
        key = tuple(corpus.manifest["records"][1]["identity"])
        state, brep = corpus.state_for(key, 2)
        model = CRSExpandedPointerCAD(
            hidden_dim=16, use_native_brep=True, edge_owner_context=True
        ).eval()
        raw = model._native_maps((state,), [brep])[0]
        old = model.candidate_view(state, PointerType.EDGE, native_maps=raw)
        model.gnn_candidate_context = True
        context = model._native_maps((state,), [brep])[0]
        new = model.candidate_view(state, PointerType.EDGE, native_maps=context)
        assert [e.external_key for e in old] == [e.external_key for e in new]
        for a, b in zip(old, new):
            graph = context[3].get(a.external_key)
            if graph is not None:
                assert graph.shape == (128,)
                torch.testing.assert_close(b.embedding, a.embedding + 0.1 * graph)
        torch.testing.assert_close(
            model.feedback_for(PointerType.EDGE, old, 0),
            model.feedback_for(PointerType.EDGE, new, 0),
        )
        scores = model.query_heads.score(torch.randn(16), new, PointerType.EDGE)
        scores.sum().backward()
        assert any(
            p.grad is not None and bool(p.grad.abs().sum())
            for p in model.brep.graph_encoder.parameters()
        )
    finally:
        corpus.close()
        torch.set_num_threads(prior)


def test_teacher_reorder_carries_candidate_key_and_keeps_expanded_units():
    ss = specs(n=4)
    for i, s in enumerate(ss):
        s["teacher_candidate_key"] = ExternalKey(str(i))
    ordered = teacher_order(
        ss, randomize=True, generator=torch.Generator().manual_seed(9)
    )
    for s in ordered:
        assert s["teacher_candidate_key"] == ExternalKey(str(s["target_index"]))
    expanded = [
        dict(s, selection_role=replace(s["selection_role"], unit_id=0)) for s in ss
    ]
    assert teacher_order(expanded, randomize=True) == expanded
    b = bank().permute_storage([3, 2, 1, 0])
    _, positive, _ = teacher_masks(ordered, [b] * 4, remaining_set=True)
    assert positive[0].all()
    # Same logical targets under storage remapping; stale row indices are ignored.
    model = tiny()
    model.candidate_view = MethodType(lambda self, *a, **kw: b, model)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
    out = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[ExecutionState()],
        pointer_specs=[ordered],
    )
    for s in out.pointer_specs_by_example[0]:
        assert b.index_to_external(s["target_index"]) == s["teacher_candidate_key"]


def test_live_predictor_no_repeat_does_not_use_gt_length():
    from tests.test_pointer_v06_inference import _tiny_predictor

    predictor, model = _tiny_predictor()
    b = bank(n=2)
    model.pointer_no_repeat = True
    model.candidate_view = lambda *a, **kw: b
    model.query_heads.score = lambda *a, **kw: torch.tensor([9.0, 1.0])
    model.feedback_for = lambda *a, **kw: torch.zeros(4)
    predictor.state = ExecutionState()
    predictor.action_atoms = ["<sf>"]
    # The predictor never receives a target set or list length.
    assert predictor.pointer("EDGE", "edges[0]")["index"] == 0
    assert predictor.pointer("EDGE", "edges[1]")["index"] == 1
    from models.crs_pointercad.inference_v06 import GenerationFailure

    with pytest.raises(GenerationFailure, match="selection_exhausted"):
        predictor.pointer("EDGE", "edges[2]")


def test_public_training_loss_honors_masked_logits():
    model = tiny().train()
    model.pointer_remaining_set = True
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    out = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[ExecutionState()],
        pointer_specs=[specs()],
    )
    loss, metrics = model.training_loss(
        out, grammar_targets=torch.zeros((1, 9), dtype=torch.long)
    )
    assert torch.isfinite(loss) and metrics["valid_pointer_slots"] == 3
    loss.backward()
    assert bool(model.query_heads.queries["PTR_EDGE"].weight.grad.abs().sum())


def test_p0_loss_and_gradients_match_existing_categorical_objective():
    from models.crs_pointercad.heads import pointer_single_positive_ce_per_slot

    torch.manual_seed(17)
    logits = [torch.randn(n, requires_grad=True) for n in (1, 8, 512)]
    positives = [torch.arange(x.numel()) == x.numel() - 1 for x in logits]
    valid = [torch.ones_like(p) for p in positives]
    expected, _ = pointer_single_positive_ce_per_slot(logits, positives)
    actual, _ = remaining_set_loss(logits, positives, valid, [False] * 3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual, logits, retain_graph=True)
    b = torch.autograd.grad(expected, logits)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
