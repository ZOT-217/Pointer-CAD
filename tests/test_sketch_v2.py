"""Bounded Sketch-v2 contracts; complex curves below are synthetic fixtures."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import pytest
import torch
from models.crs_pointercad.sequence import Stage2QwenCollator, frozen_grammar_vocabulary
from models.crs_pointercad.sketch_v2 import VERSION, compile_sketch_v2
from models.crs_pointercad.numeric_v2 import (
    ROLES,
    NumericFeedbackConfig,
    numeric_role,
    enable_numeric_v2,
    inject_numeric_feedback,
    calibrated_mse,
)


def fixture():
    p = Path(__file__).parent / "fixtures/pointer_v06_b3_17_action.json.gz"
    r = json.loads(gzip.decompress(p.read_bytes()))
    r["conditioning"] = {
        "text": "Construct the CAD model.",
        "source": "expanded9k_fixed_constant",
    }
    return r


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, *args, **kwargs):
        return "prefix"

    def __call__(self, text, **kwargs):
        return {"input_ids": [10 + ord(c) % 120 for c in text]}


def collate(r):
    return Stage2QwenCollator(
        Tokenizer(),
        grammar_vocabulary=frozen_grammar_vocabulary([r]),
        stage2_conditioning="text_only",
        sketch_version=VERSION,
    )(r)


def test_real_fixture_topology_positions_and_pointers():
    old = fixture()
    snapshot = deepcopy(old)
    new = compile_sketch_v2(old)
    assert old == snapshot
    assert len(new["command"]["tokens"]) < len(old["command"]["tokens"])
    assert new["candidate_banks"] == old["candidate_banks"]
    vertices = {}
    for site in new["vertex_topology"]:
        registry = vertices.setdefault(site["loop"], {})
        if not registry:
            assert site["definition"] and site["vertex"] == 0
        if site["definition"]:
            assert site["vertex"] == len(registry)
            registry[site["vertex"]] = site["value_si"]
        else:
            assert registry[site["vertex"]] == site["value_si"]
    assert any(not s["definition"] and s["vertex"] == 0 for s in new["vertex_topology"])
    seq = collate(new)
    for before, after, position in zip(
        old["pointer_targets"], new["pointer_targets"], seq.pointer_positions
    ):
        assert before["target_candidate"] == after["target_candidate"]
        assert (
            after["position"] == new["position_map"]["boundaries"][before["position"]]
        )
        assert seq.token_spans[position.command_position].token.endswith("_ptr>")
    for slot in seq.numeric_feedback:
        span = seq.token_spans[slot["position"]]
        assert span.end - span.start == 1
        assert span.start == slot["model_position"]
    for target in seq.scalar_positions:
        assert (
            target.model_position + 1 == seq.token_spans[target.command_position].start
        )
    for target, record in zip(
        seq.structured_record_positions, seq.structured_record_targets
    ):
        assert all(
            target.model_position < seq.token_spans[c["position"]].start
            for c in record["components"]
        )


def test_fixed_slots_decimal_length_and_action_slicing():
    from models.crs_pointercad.training_v05 import action_inputs_v05

    r = compile_sketch_v2(fixture())
    seq = collate(r)
    changed = deepcopy(r)
    for slot in changed["numeric_sidecar"]:
        if slot["numeric_type"] != "INTEGER" and float(slot["value"]) == 0:
            changed["command"]["tokens"][slot["position"]] = (
                "0.000000000000000000000000000"
            )
    other = collate(changed)
    assert torch.equal(seq.input_ids, other.input_ids)
    for action in seq.action_boundaries:
        ids, mask, local = action_inputs_v05(seq, action.action_index)
        for s in seq.numeric_feedback:
            if s["action_index"] == action.action_index:
                assert 0 <= local(s["model_position"]) < ids.shape[1]
    with pytest.raises(ValueError, match="versions differ"):
        Stage2QwenCollator(
            Tokenizer(),
            grammar_vocabulary=frozen_grammar_vocabulary([r]),
            stage2_conditioning="text_only",
        )(r)


@pytest.mark.parametrize("scale", [0.025, 0.05, 0.1])
def test_normalization_no_clipping_and_equivalent_loss_gradients(scale):
    config = NumericFeedbackConfig(length_scale=scale)
    for role in ROLES:
        for value in (-1e6, -0.05, 0.0, 81.86, 1e6):
            assert config.physical(
                config.normalize(value, role), role
            ) == pytest.approx(value)
    assert config.normalize(81.86, "knot") == 81.86
    p = torch.tensor([0.1, 0.2], requires_grad=True)
    t = torch.tensor([0.0, 0.1])
    a = torch.autograd.grad(calibrated_mse(p, t), p)[0]
    b = torch.autograd.grad(
        calibrated_mse(p, t, residual_scale=scale, coefficient=scale**2), p
    )[0]
    torch.testing.assert_close(a, b)
    for kind, path, expected in [
        ("LENGTH", "origin.x", "length"),
        ("ANGLE", "", "angle"),
        ("INTEGER", "degree", "integer"),
        ("SCALAR", "knots[2]", "knot"),
        ("SCALAR", "weights[1]", "weight"),
        ("SCALAR", "normal.x", "direction"),
        ("SCALAR", "", "scalar"),
    ]:
        assert numeric_role(kind, path) == expected


def test_numeric_encoder_causality_forward_backward():
    from models.crs_pointercad.model import CRSExpandedPointerCAD

    torch.manual_seed(5)
    model = enable_numeric_v2(
        CRSExpandedPointerCAD(
            hidden_dim=32, use_native_brep=False, numeric_profile="v05", vocab_size=160
        )
    ).eval()
    ids = torch.ones((1, 6), dtype=torch.long)
    embeddings = model.base_model.get_input_embeddings()(ids)
    slot = dict(model_position=3, value=0.04, numeric_role="length")
    a = inject_numeric_feedback(model, embeddings, [slot])
    b = inject_numeric_feedback(model, embeddings, [{**slot, "value": 100.0}])
    h1 = model._backbone_forward(a, torch.ones_like(ids)).last_hidden_state
    h2 = model._backbone_forward(b, torch.ones_like(ids)).last_hidden_state
    torch.testing.assert_close(h1[:, :3], h2[:, :3])
    assert not torch.allclose(h1[:, 4], h2[:, 4])
    scalar, records = model.numeric_heads(h1)
    loss = scalar.square().mean() + records["FRAME3"].square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.numeric_encoder.projection[0].weight.grad.norm() > 0
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


@pytest.fixture
def geometry():
    root = Path("/mnt/afs/L202500475/CAD-MLLM-Pipeline/src")
    if not root.exists():
        pytest.skip("B3 parser checkout unavailable")
    sys.path.insert(0, str(root))
    pytest.importorskip("cadquery")
    from scripts.sketch_v2_grammar import SketchCursorV2
    from cadquery2crs.representation.geometry_parser_v02 import parse_geometry_v02

    return SketchCursorV2, parse_geometry_v02


def test_synthetic_all_seven_curves_and_periodic_fallback(geometry):
    Cursor, parse = geometry
    point = lambda x, y: ["<lv>", str(x), "<lv>", str(y)]
    cases = {
        "Line3D": ["<line>", *point(0, 0), *point(1, 0)],
        "Arc3D": ["<arc>", *point(1, 0), *point(0, 1), *point(0, 0), "<or>", "CCW"],
        "Circle3D": ["<circle>", *point(0, 0), "<lv>", "1"],
        "Ellipse3D": ["<ellipse>", *point(0, 0), "<av>", "0", "<lv>", "2", "<lv>", "1"],
        "EllipticalArc3D": [
            "<earc>",
            *point(0, 0),
            "<av>",
            "0",
            "<lv>",
            "2",
            "<lv>",
            "1",
            "<av>",
            "0",
            "<av>",
            "1",
        ],
        "Polyline3D": [
            "<polyline>",
            "<iv>",
            "3",
            "<pt>",
            *point(0, 0),
            "<pt>",
            *point(1, 0),
            "<pt>",
            *point(1, 1),
        ],
        "NurbsCurve3D": [
            "<nurbs>",
            "<iv>",
            "1",
            "<iv>",
            "2",
            "<cp>",
            *point(0, 0),
            "<cp>",
            *point(1, 0),
            "<iv>",
            "4",
            "<sv>",
            "0",
            "<sv>",
            "0",
            "<sv>",
            "81.86",
            "<sv>",
            "81.86",
            "<sv>",
            "1",
            "<sv>",
            "1",
            "<bool>",
            "false",
        ],
    }
    for name, atoms in cases.items():
        cursor = Cursor(["<sx>", *atoms])
        curve, _ = parse(cursor)
        assert type(curve).__name__ == name
        assert cursor.position == len(cursor.tokens)
    cursor = Cursor(["<sx>", *cases["Line3D"], "<sx>", "<line>", "<iv>", "<iv>"])
    first, _ = parse(cursor)
    last, _ = parse(cursor)
    assert first.end_point is last.start_point
    assert first.start_point is last.end_point
    cursor = Cursor(["<sl>", "<sx>", "<line>", "<iv>", "0", "<iv>", "0"])
    cursor.take()
    with pytest.raises(ValueError):
        parse(cursor)
    periodic = [*cases["NurbsCurve3D"][:-1], "true"]
    cursor = Cursor(["<sx>", *periodic])
    parse(cursor)
    assert not cursor.vertices


def test_authored_seven_curve_compiler_and_parser(geometry):
    import importlib.util
    from cadquery2crs.representation import ActionProgram, get_profile
    from cadquery2crs.supervision.bindings_v05 import fixture_bindings_v05
    from cadquery2crs.supervision.compiler_v06 import compile_supervision_v06
    from cadquery2crs.supervision.serialization_v06 import serialize_supervision_v06
    from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
    from scripts.sketch_v2_grammar import CausalSketchGrammarV2

    path = Path(
        "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021/tests/pointer_v02_fixtures.py"
    )
    spec = importlib.util.spec_from_file_location("v2_authored_cases", path)
    f = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = f
    spec.loader.exec_module(f)
    action = f.sketch_action()
    command = get_profile("pointer/0.3").encode_program(
        ActionProgram((action,)), context=f.STATE, result_bodies=("body_000001",)
    )
    bindings = f.supplied_bindings(action, command.tokens)
    targets = compile_supervision_v06(
        command,
        bindings=fixture_bindings_v05(
            command,
            bindings,
            action_offset=1,
            profile_count=f.STATE.profile_count,
            reference_count=f.STATE.reference_count,
        ),
        result_bodies=("body_000001",),
    )
    old = json.loads(serialize_supervision_v06(targets))
    new = compile_sketch_v2(old)
    assert {r["record_type"] for r in new["command"]["record_layouts"]} >= {
        "Line3D",
        "Arc3D",
        "Circle3D",
        "Ellipse3D",
        "EllipticalArc3D",
        "NurbsCurve3D",
        "Polyline3D",
    }
    assert all(f["kind"] == "EllipticalArc3D" for f in new["sketch_fallbacks"])
    parser = CausalSketchGrammarV2(
        CausalBindingsV02(bindings.execution_id, bindings.banks),
        action_offset=1,
        profile_count=f.STATE.profile_count,
        reference_count=f.STATE.reference_count,
    )
    status = parser._status(new["command"]["tokens"])
    assert status.program_complete and len(status.complete_actions) == 1
    # Same represented geometry after decoding, not a claim of full-CRS losslessness.
    from cadquery2crs.representation.parser_v03 import parse_program_v03

    reference = parse_program_v03(
        command.tokens,
        bindings=bindings,
        profile_version="0.3",
        action_offset=1,
        profile_count=f.STATE.profile_count,
        reference_count=f.STATE.reference_count,
    )
    assert status.complete_actions == reference.actions
    # Causal inference roles must match the compiled training sidecar, including
    # FRAME3, NURBS knots/weights, integer counts, and all analytic curve fields.
    for slot in new["numeric_sidecar"]:
        decision = parser._status(
            new["command"]["tokens"][: slot["position"]]
        ).pending_decision
        assert decision is not None and decision.category == "numeric"
        role = getattr(
            decision, "numeric_role", numeric_role(decision.numeric_kind.value)
        )
        assert role == slot["numeric_role"], (slot, role)


def test_scalar_and_frame_generation_share_encoder_path():
    pytest.importorskip("transformers")
    from test_pointer_v06_inference import _tiny_predictor
    from models.crs_pointercad.numeric_v2 import NumericEncoder

    predictor, model = _tiny_predictor()
    model.numeric_encoder = NumericEncoder(4)
    predictor.sketch_version = VERSION
    # Test fixture tokenizer splits markers; its single-space token is the slot.
    old_encode = predictor.collator._encode_atom
    predictor.collator._encode_atom = lambda a: [1] if a == " " else old_encode(a)
    for value in [0.03, 0.029999999329447746, 1e8]:
        model.numeric_heads.scalar.bias.data.fill_(value)
        before = len(predictor._all_ids())
        atom = predictor.numeric_atom("LENGTH", numeric_role="length")
        assert len(predictor._all_ids()) == before + 1
        expected = model.numeric_encoder([float(atom)], ["length"])
        torch.testing.assert_close(predictor.action_embeddings[-1][0], expected)
    predictor.record_type = "FRAME3"
    predictor.record_values = [
        0.0,
        0.02,
        -0.04,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    before = len(predictor._all_ids())
    for i in range(12):
        role = "length" if i < 3 else "direction"
        atom = predictor.numeric_atom(
            "LENGTH" if i < 3 else "SCALAR", numeric_role=role
        )
        torch.testing.assert_close(
            predictor.action_embeddings[-1][0],
            model.numeric_encoder([float(atom)], [role]),
        )
    assert len(predictor._all_ids()) == before + 12
    before = len(predictor._all_ids())
    predictor.forced_atoms(
        ["<lv>", "0.03000000000001"],
        numeric_slots=[{"position": 1, "numeric_role": "length"}],
    )
    assert len(predictor._all_ids()) == before + len(old_encode("<lv>")) + 1
    torch.testing.assert_close(
        predictor.action_embeddings[-1][0],
        model.numeric_encoder([0.03000000000001], ["length"]),
    )
    with pytest.raises(ValueError, match="causal numeric metadata"):
        predictor.forced_atoms(["0.03"])


def test_numeric_encoder_checkpoint_scales_and_position_aliases():
    from models.crs_pointercad.numeric_v2 import NumericEncoder
    from models.crs_pointercad.sketch_v2 import PositionMap

    encoder = NumericEncoder(8, NumericFeedbackConfig(length_scale=0.025))
    restored = NumericEncoder(8)
    restored.load_state_dict(encoder.state_dict(), strict=True)
    assert restored.config == encoder.config
    torch.testing.assert_close(
        encoder([0.08, 81.86], ["length", "knot"]),
        restored([0.08, 81.86], ["length", "knot"]),
    )
    m = PositionMap(8, {2, 3, 4}, {2: 1, 3: 1, 4: 1})
    assert m.remap({"position": 4, "end": 8, "span": {"start": 1, "end": 5}}) == {
        "position": 1,
        "end": 5,
        "span": {"start": 1, "end": 2},
    }


def test_shared_loop_closure_and_profile_reset(geometry):
    Cursor, parse = geometry
    first = ["<sx>", "<line>", "<lv>", "0", "<lv>", "0", "<lv>", "1", "<lv>", "0"]
    c = Cursor(["<sl>", *first, "<es>"])
    c.take()
    parse(c)
    with pytest.raises(ValueError, match="must close"):
        c.take()
    c = Cursor(["<sl>", *first, "<sx>", "<line>", "<iv>", "<iv>", "<sp>"])
    c.take()
    a, _ = parse(c)
    b, _ = parse(c)
    c.take()
    assert a.start_point is b.end_point and not c.vertices


def test_versioned_inference_checkpoint_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from dataclasses import asdict
    from types import SimpleNamespace
    from test_pointer_v06_inference import _TinyModel
    from scripts import infer_pointer_v06 as inference
    from models.crs_pointercad.native_v05 import V06_GRAMMAR_SHA256

    labels = fixture()["grammar_vocabulary"]

    def build(_grammar, _device):
        model = _TinyModel(labels)
        model.hidden_dim = 4
        model.base_model.model = SimpleNamespace()
        return model

    original = build(None, None)
    enable_numeric_v2(original, NumericFeedbackConfig(length_scale=0.025))
    metadata = {
        "representation": "pointer/0.3",
        "supervision": "0.6-causal-generative",
        "grammar_classes": labels,
        "grammar_vocabulary_sha256": V06_GRAMMAR_SHA256,
        "trainable_shapes": {
            n: list(p.shape) for n, p in original.named_parameters() if p.requires_grad
        },
        "sketch_version": VERSION,
        "numeric_output_units": "SI",
        "numeric_feedback": asdict(original.numeric_encoder.config),
    }
    path = tmp_path / "diagnostic.pt"
    torch.save(
        {
            "format": inference.FORMAT,
            "metadata": metadata,
            "global_step": 1,
            "model": original.state_dict(),
        },
        path,
    )
    monkeypatch.setattr(inference, "build_v06_model", build)
    loaded, _, step = inference.load_model(path, torch.device("cpu"))
    assert step == 1 and loaded.sketch_version == VERSION
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name])
    assert loaded.numeric_encoder.config == original.numeric_encoder.config
