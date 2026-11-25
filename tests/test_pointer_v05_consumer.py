"""Focused consumer ownership/causality checks; fixtures are authored, not OCC."""

from copy import deepcopy
from dataclasses import replace
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    CandidateView,
    ExecutionState,
    PointerType,
    Stage2QwenCollator,
    PreparedSnapshot,
    FrozenCandidateKey,
)
from models.crs_pointercad.native_v05 import (
    validate_v05_targets,
    supervision_dispatch,
    canonical_digest,
    verify_pointer_state,
)
from models.crs_pointercad.training_v05 import (
    action_inputs_v05,
    training_action_loss_v05,
    text_logits,
)

FIXTURES = json.loads(
    gzip.decompress(
        Path(__file__)
        .with_name("fixtures")
        .joinpath("pointer_v05_consumer_cases.json.gz")
        .read_bytes()
    )
)
CASES = {c["name"]: c["supervision"] for c in FIXTURES["cases"]}


class SplitTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "constant legitimate image/text conditioning"

    def __call__(self, value, **kwargs):
        return {"input_ids": [10 + ord(c) % 120 for c in value]}


def collate(record):
    record = {
        **record,
        "conditioning": {
            "text": "Construct the CAD model.",
            "source": "expanded9k_fixed_constant",
        },
    }
    vocab = {label: i for i, label in enumerate(record["grammar_vocabulary"])}
    return Stage2QwenCollator(
        SplitTokenizer(), grammar_vocabulary=vocab, stage2_conditioning="text_only"
    )(record)


def fixture_state(record):
    """Typed test-only receipt; never available to production release admission."""
    step = record["execution"]["action_offset"]
    metadata = {
        "step_index": step,
        "active_bodies": [],
        "historical_bodies": [],
        "body_nodes": [],
        "profiles": {},
        "sketch_references": {},
        "references": {},
        "candidates": {p.value[4:]: [] for p in PointerType},
    }
    for bank in record["candidate_banks"]:
        kind = bank["kind"]
        for candidate in bank["candidates"]:
            key = candidate["key"]
            metadata["candidates"][kind].append(
                {"key": key, "geometry": None, "metadata": {}}
            )
            if kind == "BODY":
                metadata["active_bodies"].append(key["owner"])
                metadata["body_nodes"].append(
                    {
                        "body_id": key["owner"],
                        "creation_action_index": 0,
                        "producer_operation": "Extrude",
                        "predecessors": [],
                        "geometry": {"faces": [{"area": 1.0}]},
                    }
                )
    snapshot = PreparedSnapshot(metadata)
    state = ExecutionState.from_runtime_snapshot(snapshot)
    state.certified_snapshot, state.certified_execution_id = (
        snapshot,
        record["execution"]["execution_id"],
    )
    state.certified_provenance = {
        "state": metadata,
        "verified_pointer_targets": {
            t["position"]: canonical_digest(t) for t in record["pointer_targets"]
        },
    }
    for kind in ("FACE", "EDGE"):
        attr = "native_" + kind.lower() + "_embeddings"
        setattr(
            state,
            attr,
            {
                FrozenCandidateKey.from_dict(row["key"]): torch.arange(128).float()
                / 128
                for row in metadata["candidates"][kind]
            },
        )
    return state


@pytest.mark.parametrize("name", list(CASES))
def test_descriptor_ownership_and_causal_mapping(name):
    record = CASES[name]
    counts = validate_v05_targets(record)
    sequence = collate(record)
    assert len(sequence.grammar_positions) == counts["grammar_targets"]
    assert (
        len(sequence.scalar_positions)
        == counts["parameter_targets"] + counts["geometry_scalar_targets"]
    )
    assert (
        sum(len(r["components"]) for r in sequence.structured_record_targets)
        == counts["record_components"]
    )
    assert (
        len(sequence.record_associations) + len(sequence.structured_record_targets)
        == counts["record_targets"]
    )
    for target in sequence.scalar_positions + sequence.grammar_positions:
        assert (
            target.model_position
            == sequence.token_spans[target.command_position].start - 1
        )
    for target in sequence.pointer_positions + sequence.structured_record_positions:
        assert (
            target.model_position
            == sequence.token_spans[target.command_position].end - 1
        )
    assert all(
        t.model_position < sequence.token_spans[t.command_position].end - 1
        for t in sequence.text_positions
    )
    assert not {t.command_position for t in sequence.text_positions} & {
        t.command_position for t in sequence.grammar_positions
    }
    assert all(
        t["prediction"] is False
        for t in sequence.deterministic_annotations + sequence.derived_annotations
    )
    if sequence.pointer_positions:
        assert {t.command_position for t in sequence.pointer_positions} <= {
            t.command_position for t in sequence.grammar_positions
        }


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "record_duplicate", "unit", "dimension", "version"]
)
def test_missing_or_duplicate_channels_fail(bad):
    record = deepcopy(CASES["sketch-roles-7"])
    if bad == "missing":
        del record["geometry_scalar_targets"]
    elif bad == "duplicate":
        record["geometry_scalar_targets"].append(record["geometry_scalar_targets"][0])
    elif bad == "record_duplicate":
        record["record_targets"][1]["numeric_owner"] = "record"
    elif bad == "unit":
        record["geometry_scalar_targets"][0]["unit"] = "millimetre"
    elif bad == "dimension":
        record["record_targets"][0]["components"].pop()
    else:
        record["profile"]["version"] = "0.1"
    with pytest.raises(ValueError):
        validate_v05_targets(record)


def test_full_planes_mirror_and_axis_endpoint_head_dimensions():
    from models.crs_pointercad.heads import NumericHeads

    old, new = NumericHeads(16), NumericHeads(16, "v05")
    assert (
        old.records["AXIS3"].out_features == 7
        and old.records["PLANE3"].out_features == 9
    )
    assert (
        new.records["AXIS3"].out_features == 6
        and new.records["PLANE3"].out_features == 12
    )
    assert NumericHeads(16).load_state_dict(old.state_dict()).missing_keys == []
    assert CASES["mirror-True"]["record_targets"][0]["record_type"] == "FRAME3"
    assert CASES["split-True-True"]["record_targets"][0]["record_type"] == "PLANE3"


def test_unavailable_pointer_head_is_explicitly_unsupported():
    record = deepcopy(CASES["b2-boolean-empty-tools"])
    record["pointer_targets"][0]["kind"] = "VERTEX"
    record["pointer_targets"][0]["target_candidate"]["kind"] = "VERTEX"
    with pytest.raises(ValueError, match="no prediction head for VERTEX"):
        validate_v05_targets(record)


def test_version_dispatch_and_vocabulary_never_mix_legacy_and_v05():
    from models.crs_pointercad.sequence import frozen_grammar_vocabulary

    record = CASES["b2-boolean-empty-tools"]
    legacy = {"command": {"tokens": ["<op>", "Boolean", "<eos>"]}}
    assert supervision_dispatch(legacy) == "0.4-causal-targets"
    assert supervision_dispatch(record) == "0.5-causal-targets"
    assert frozen_grammar_vocabulary([record]) == {
        label: i for i, label in enumerate(record["grammar_vocabulary"])
    }
    with pytest.raises(ValueError, match="cannot mix"):
        frozen_grammar_vocabulary([record, legacy])
    for version, profile in (
        ("0.5-causal-targets", "0.1"),
        ("0.4-causal-targets", "0.2"),
        ("0.6", "0.2"),
    ):
        with pytest.raises(ValueError, match="unsupported"):
            supervision_dispatch(
                {
                    "supervision_version": version,
                    "profile": {"name": "pointer", "version": profile},
                }
            )


def test_target_values_do_not_change_predictions_with_fixed_legitimate_prefix():
    torch.manual_seed(19)
    record = deepcopy(CASES["sketch-roles-7"])
    sequence = collate(record)
    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=len(record["grammar_vocabulary"]),
        use_native_brep=False,
        numeric_profile="v05",
        vocab_size=256,
    ).eval()
    ids, mask, local = action_inputs_v05(sequence, 0)
    # Direct backbone inputs test the actual causal mask independently of loss
    # bookkeeping, with identical prefix state and no target-side features.
    state = ExecutionState()

    def forward(values):
        return model.forward_ragged(
            input_ids=values, attention_mask=mask, states=[state], pointer_specs=[[]]
        )

    original = forward(ids)
    for target in (
        sequence.scalar_positions[0],
        sequence.structured_record_positions[0],
        sequence.text_positions[0],
    ):
        site = local(target.model_position)
        changed = ids.clone()
        changed[:, site + 1 :] = (changed[:, site + 1 :] + 3) % 256
        output = forward(changed)
        assert torch.equal(ids[:, : site + 1], changed[:, : site + 1])
        torch.testing.assert_close(
            original.hidden_states[:, site],
            output.hidden_states[:, site],
            rtol=0,
            atol=1e-6,
        )
        torch.testing.assert_close(
            original.grammar_logits[:, site],
            output.grammar_logits[:, site],
            rtol=0,
            atol=1e-6,
        )
        torch.testing.assert_close(
            original.scalar_predictions[:, site],
            output.scalar_predictions[:, site],
            rtol=0,
            atol=1e-6,
        )
        for kind in ("FRAME3", "PLANE3", "AXIS3"):
            torch.testing.assert_close(
                original.record_predictions[kind][:, site],
                output.record_predictions[kind][:, site],
                rtol=0,
                atol=1e-6,
            )
        torch.testing.assert_close(
            text_logits(model, original.hidden_states[0, site : site + 1]),
            text_logits(model, output.hidden_states[0, site : site + 1]),
            rtol=0,
            atol=1e-6,
        )
    # Next-subtoken TEXT has a language loss through the existing embedding
    # head in the tiny fixture, not a finite grammar class.
    logits = text_logits(
        model,
        original.hidden_states[
            0, local(sequence.text_positions[0].model_position)
        ].unsqueeze(0),
    )
    assert logits.shape == (1, 256)


def test_pointer_teacher_feedback_cannot_reveal_current_target():
    torch.manual_seed(20)
    record = deepcopy(CASES["b2-boolean-empty-tools"])
    state = fixture_state(record)
    row = deepcopy(state.certified_provenance["state"]["candidates"]["BODY"][0])
    row["key"]["owner"] = "another_body"
    metadata = deepcopy(state.certified_provenance["state"])
    metadata["candidates"]["BODY"].append(row)
    metadata["active_bodies"].append("another_body")
    metadata["body_nodes"].append(
        {
            **metadata["body_nodes"][0],
            "body_id": "another_body",
            "geometry": {"faces": [{"area": 3.0}]},
        }
    )
    snapshot = PreparedSnapshot(metadata)
    state = ExecutionState.from_runtime_snapshot(snapshot)
    state.certified_snapshot, state.certified_execution_id = snapshot, "test-only"
    sequence = collate(record)
    ids, mask, local = action_inputs_v05(sequence, 0)
    target = sequence.pointer_positions[0]
    site = local(target.model_position)
    feedback = local(sequence.feedback_positions[0])
    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=115,
        use_native_brep=False,
        numeric_profile="v05",
        vocab_size=256,
        registry_context_mode="TYPE_POOLED",
    ).eval()

    def forward(index):
        return model.forward_ragged(
            input_ids=ids,
            attention_mask=mask,
            states=[state],
            pointer_specs=[
                [
                    {
                        "position": site,
                        "feedback_position": feedback,
                        "pointer_type": PointerType.BODY,
                        "target_index": index,
                    }
                ]
            ],
        )

    one, two = forward(0), forward(1)
    torch.testing.assert_close(
        one.pointer_logits[0], two.pointer_logits[0], rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        one.hidden_states[:, :feedback],
        two.hidden_states[:, :feedback],
        rtol=0,
        atol=1e-6,
    )
    assert not torch.equal(
        one.hidden_states[:, feedback:], two.hidden_states[:, feedback:]
    )


def test_losses_count_optional_declarations_text_and_nurbs_once():
    torch.manual_seed(21)
    for name in (
        "sketch-roles-7",
        "b2-variable-local-nurbs",
        "b2-variable-world-nurbs",
        "b2-variable-nurbs-surface",
        "transform-RotateTransform",
        "split-True-True",
        "mirror-True",
    ):
        record = CASES[name]
        sequence = collate(record)
        state = fixture_state(record)
        model = CRSExpandedPointerCAD(
            hidden_dim=16,
            grammar_vocab_size=len(record["grammar_vocabulary"]),
            numeric_profile="v05",
            use_native_brep=False,
            vocab_size=256,
        )
        loss, metrics = training_action_loss_v05(
            model, sequence, record, 0, state, None
        )
        assert torch.isfinite(loss)
        loss.backward()
        accounting = metrics["accounting"]
        assert (
            accounting["parameter_scalar"]
            + accounting["geometry_scalar"]
            + accounting["record_components"]
            == sequence.supervision_counts["numeric_components"]
        )
        assert accounting["grammar"] == len(record["grammar_targets"])
        assert accounting["pointer"] == len(record["pointer_targets"])
        assert accounting["record_associations"] == len(sequence.record_associations)
        if record["text_targets"]:
            assert accounting["text_subtokens"] > len(record["text_targets"])
            assert model.base_model.embedding.weight.grad is not None


def test_native_activation_checkpoint_preserves_predictions_gradients_and_bn_buffers(
    monkeypatch,
):
    """Storage scheduling must preserve BatchNorm, including its update count."""
    record = CASES["b2-boolean-empty-tools"]
    sequence = collate(record)
    torch.manual_seed(23)
    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=len(record["grammar_vocabulary"]),
        numeric_profile="v05",
        use_native_brep=False,
        vocab_size=256,
    )
    model.brep = torch.nn.Sequential(
        torch.nn.Conv2d(8, 16, 3, padding=1),
        torch.nn.BatchNorm2d(16),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(16, 128),
    )
    checkpointed = deepcopy(model)
    checkpointed.native_activation_checkpoint = True
    inputs = torch.randn(4, 8, 4, 4)

    def native(self, states, breps=None):
        features = self.brep(inputs)
        # Test-only causal Native embedding receipt; no producer/resolver runs.
        owner = record["pointer_targets"][0]["target_candidate"]["owner"]
        key = FrozenCandidateKey("FACE", owner, 0)
        return [({key: features[0]}, {}, {owner: [features[0]]})]

    monkeypatch.setattr(CRSExpandedPointerCAD, "_native_maps", native)
    losses = []
    for current in (model, checkpointed):
        torch.manual_seed(24)
        loss, _ = training_action_loss_v05(
            current, sequence, record, 0, fixture_state(record), None
        )
        losses.append(loss.detach())
        loss.backward()
        assert bool(torch.count_nonzero(current.brep[0].weight.grad))
        assert current.brep[1].num_batches_tracked.item() == 1
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=1e-6)
    for (name, one), (same_name, two) in zip(
        model.named_parameters(), checkpointed.named_parameters()
    ):
        assert name == same_name
        assert (one.grad is None) == (two.grad is None)
        if one.grad is not None:
            torch.testing.assert_close(one.grad, two.grad, rtol=0, atol=1e-6)
    for one, two in zip(model.buffers(), checkpointed.buffers()):
        torch.testing.assert_close(one, two, rtol=0, atol=0)


def test_certified_uvnet_attention_discarded_weights_preserves_outputs_and_gradients():
    """The certified path requests the existing MHA output without its unused matrix."""
    from pcad_extended.networks.brep import _EdgeConv

    torch.manual_seed(25)
    dense = _EdgeConv(16, 16, 16, num_heads=4).eval()
    compact = deepcopy(dense)
    compact.need_attention_weights = False
    assert dense.need_attention_weights
    assert not compact.need_attention_weights

    class TinyGraph:
        @staticmethod
        def edges():
            return torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 0])

    node = torch.randn(4, 16)
    edge = torch.randn(4, 16)
    outputs = []
    for layer in (dense, compact):
        out = layer(TinyGraph(), node, edge)
        outputs.append(out.detach())
        out.square().mean().backward()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)
    for (name, one), (same_name, two) in zip(
        dense.named_parameters(), compact.named_parameters()
    ):
        assert name == same_name
        torch.testing.assert_close(one.grad, two.grad, rtol=2e-5, atol=2e-6)


def test_certified_banks_preserve_order_and_ignore_unselected_registry_rows():
    metadata = {
        "step_index": 2,
        "active_bodies": ["body_b"],
        "historical_bodies": ["body_a"],
        "body_nodes": [
            {
                "body_id": k,
                "geometry": {"faces": [{"area": 1.0}]},
                "producer_operation": "Extrude",
                "creation_action_index": i,
                "predecessors": [],
            }
            for k, i in (("body_a", 0), ("body_b", 1))
        ],
        "references": {"selected": {"type": "Plane3D"}, "unused": {"type": "Plane3D"}},
        "candidates": {
            "BODY": [
                {"key": {"kind": "BODY", "owner": k, "local_index": 0}, "metadata": {}}
                for k in ("body_b", "body_a")
            ],
            "RESOLVED_GEOMETRY": [
                {
                    "key": {
                        "kind": "RESOLVED_GEOMETRY",
                        "owner": "selected",
                        "local_index": 0,
                    },
                    "geometry": {"type": "Plane3D"},
                }
            ],
        },
    }
    snapshot = PreparedSnapshot(metadata)
    state = ExecutionState.from_runtime_snapshot(snapshot)
    state.certified_snapshot = snapshot
    assert [
        e.external_key.owner for e in CandidateView(state).bank(PointerType.BODY)
    ] == ["body_b", "body_a"]
    assert [
        e.external_key.owner
        for e in CandidateView(state).bank(PointerType.RESOLVED_GEOMETRY)
    ] == ["selected"]
    with pytest.raises(ValueError, match="filtered"):
        CandidateView(state).bank(PointerType.BODY, {"role": "tool"})


def test_equal_candidate_tuple_does_not_admit_independent_execution():
    record = CASES["b2-boolean-empty-tools"]
    target = record["pointer_targets"][0]
    state = fixture_state(record)
    state.certified_provenance.update(
        {"execution_id": "independent-execution", "action_offset": 1}
    )
    proof = {
        "execution_id": "independent-execution",
        "snapshot_step": state.action_index,
    }
    # Same CandidateKey/index is intentionally retained across both executions.
    assert (
        state.certified_provenance["state"]["candidates"]["BODY"][
            target["target_index"]
        ]["key"]
        == target["target_candidate"]
    )
    with pytest.raises(ValueError, match="mixed execution"):
        verify_pointer_state(target, {"proof": proof}, state, SimpleNamespace())


def test_bank_reorder_requires_new_order_proof_and_local_index():
    keys = [
        {"kind": "PROFILE", "owner": name, "local_index": 0}
        for name in ("profile_a", "profile_b")
    ]

    def make(order, index):
        rows = [
            {"key": keys[i], "geometry": {"fixture": i}, "metadata": {}} for i in order
        ]
        metadata = {
            "step_index": 2,
            "active_bodies": [],
            "historical_bodies": [],
            "body_nodes": [],
            "profiles": {key["owner"]: {} for key in keys},
            "candidates": {"PROFILE": rows},
        }
        state = ExecutionState(
            action_index=2,
            certified_snapshot=PreparedSnapshot(metadata),
            certified_execution_id="fixture-one-execution",
        )
        state.certified_provenance = {
            "execution_id": state.certified_execution_id,
            "record_pack_sha256": "pack-one",
            "action_offset": 0,
            "state": metadata,
            "view": {},
            "state_sha256": canonical_digest(metadata),
            "view_sha256": canonical_digest({}),
        }
        target = {
            "kind": "PROFILE",
            "execution_id": state.certified_execution_id,
            "snapshot_step": 2,
            "execution_action_index": 2,
            "action_index": 2,
            "position": 3,
            "json_path": "$.features.fixture.profiles[0]",
            "canonical_target": {"profile_id": "profile_b"},
            "target_index": index,
            "target_candidate": keys[1],
        }
        proof = {
            "execution_id": state.certified_execution_id,
            "record_pack_sha256": "pack-one",
            "snapshot_step": 2,
            "kind": "PROFILE",
            "bank_index": index,
            "candidate": keys[1],
            "ordered_bank_sha256": canonical_digest([row["key"] for row in rows]),
            "candidate_row_sha256": canonical_digest(rows[index]),
            "state_sha256": canonical_digest(metadata),
            "view_sha256": canonical_digest({}),
            "native": None,
            "registry": "profiles",
        }
        association = {
            "position": 3,
            "action_index": 2,
            "json_path": target["json_path"],
            "representative": target["canonical_target"],
            "proof": proof,
        }
        return state, target, association

    one, target, association = make([0, 1], 1)
    two, reordered, proof = make([1, 0], 0)
    assert verify_pointer_state(target, association, one, None) == verify_pointer_state(
        reordered, proof, two, None
    )
    with pytest.raises(ValueError, match="bank"):
        verify_pointer_state(target, association, two, None)
    stale = deepcopy(proof)
    stale["proof"]["ordered_bank_sha256"] = association["proof"]["ordered_bank_sha256"]
    with pytest.raises(ValueError, match="ordered bank"):
        verify_pointer_state(reordered, stale, two, None)


def test_future_action_tokens_and_labels_are_absent_from_actual_input():
    record = CASES["b2-variable-local-nurbs"]
    sequence = collate(record)
    first = sequence.action_boundaries[0]
    # Add a future action slice using already-materialized tokens. Only this
    # test's sequence map changes; producer descriptors remain untouched.
    extra = torch.tensor([200, 201, 202])
    sequence = replace(
        sequence,
        input_ids=torch.cat((sequence.input_ids, extra)),
        action_boundaries=(
            first,
            replace(
                first,
                action_index=1,
                start=sequence.input_ids.numel(),
                end=sequence.input_ids.numel() + 3,
            ),
        ),
    )
    before, _, _ = action_inputs_v05(sequence, 0)
    changed = replace(sequence, input_ids=sequence.input_ids.clone())
    changed.input_ids[-3:] = 211
    after, _, _ = action_inputs_v05(changed, 0)
    assert torch.equal(before, after)


def test_pointer_marker_grammar_precedes_marker_and_scalar_literal():
    record = CASES["b2-boolean-empty-tools"]
    sequence = collate(record)
    pointer = sequence.pointer_positions[0]
    marker = sequence.token_spans[pointer.command_position]
    grammar = next(
        g
        for g in sequence.grammar_positions
        if g.command_position == pointer.command_position
    )
    assert grammar.model_position == marker.start - 1
    assert pointer.model_position == marker.end - 1
    assert pointer.model_position < sequence.feedback_positions[0]
    values = sequence.input_ids.clone()
    values[marker.start : marker.end] = 233
    # Grammar prediction sees the same actual input prefix even when the
    # pointer marker value changes; the pointer query is conditioned on marker.
    from models.crs_pointercad.model import CRSExpandedPointerCAD

    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=len(record["grammar_vocabulary"]),
        numeric_profile="v05",
        vocab_size=256,
        use_native_brep=False,
    ).eval()
    a, mask, local = action_inputs_v05(sequence, 0)
    b, _, _ = action_inputs_v05(replace(sequence, input_ids=values), 0)
    state = ExecutionState()
    one = model.forward_ragged(
        input_ids=a, attention_mask=mask, states=[state], pointer_specs=[[]]
    )
    two = model.forward_ragged(
        input_ids=b, attention_mask=mask, states=[state], pointer_specs=[[]]
    )
    torch.testing.assert_close(
        one.grammar_logits[0, local(grammar.model_position)],
        two.grammar_logits[0, local(grammar.model_position)],
        rtol=0,
        atol=1e-6,
    )
