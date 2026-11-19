"""CPU checks for numeric rescue alignment and autoregressive writeback."""

from __future__ import annotations

from pathlib import Path

import torch
import pytest

from scripts.probe_pointer_v06_numeric_rescue import (
    DEFAULT_BASELINE,
    NumericRescue,
    baseline_result,
    load_saved_intervention_trace,
)
from scripts.probe_pointer_v06_prefix_divergence import (
    DEFAULT_GT_PROBE,
    DEFAULT_MANIFEST,
    DEFAULT_TRACES,
    inspect_inputs,
)
from tests.test_pointer_v06_inference import _tiny_predictor


def _gt_fixture():
    atoms = ["<sx>", "<line>", "<lv>", "-0.04", "<lv>", "0.04", "<es>"]
    descriptors = [
        {"category": "grammar"},
        {"category": "grammar"},
        {"category": "grammar"},
        {"category": "numeric", "numeric_kind": "LENGTH", "component": "start_point.x"},
        {"category": "grammar"},
        {"category": "numeric", "numeric_kind": "LENGTH", "component": "start_point.y"},
        {"category": "grammar"},
    ]
    return atoms, descriptors


def test_all_aligned_scalars_replace_only_live_numeric_slots_until_grammar_diverges():
    gt, descriptors = _gt_fixture()
    rescue = NumericRescue("all_aligned_scalars", gt, descriptors, seed_position=0)
    for position, atom in enumerate(gt[:3]):
        rescue.observe_generated_atom(position, "grammar", atom, None)
    first = rescue.numeric_slot(3, "LENGTH", "-0.02464417")
    assert first["replacement"] == "-0.04"
    first["replacement_applied"] = True
    rescue.record_numeric_write(first)
    rescue.observe_generated_atom(3, "numeric", first["replacement"], "LENGTH")
    rescue.observe_generated_atom(4, "grammar", "<lv>", None)
    second = rescue.numeric_slot(5, "LENGTH", "0.039")
    assert second["replacement"] == "0.04"
    second["replacement_applied"] = True
    rescue.record_numeric_write(second)
    rescue.observe_generated_atom(5, "numeric", second["replacement"], "LENGTH")
    rescue.observe_generated_atom(6, "grammar", "<sx>", None)
    assert rescue.numeric_slot(7, "LENGTH", "0.1") is None
    result = rescue.as_dict()
    assert result["numeric_replacement_count"] == 2
    assert result["alignment_disabled_at"]["atom_index_zero_based"] == 6
    assert result["alignment_disabled_at"]["reason"] == "discrete_structure_divergence"


def test_first_scalar_mode_keeps_slot_alignment_after_unreplaced_numeric_difference():
    gt, descriptors = _gt_fixture()
    rescue = NumericRescue("first_scalar_only", gt, descriptors, seed_position=0)
    for position, atom in enumerate(gt[:3]):
        rescue.observe_generated_atom(position, "grammar", atom, None)
    first = rescue.numeric_slot(3, "LENGTH", "-0.02464417")
    assert first["replacement"] == "-0.04"
    first["replacement_applied"] = True
    rescue.record_numeric_write(first)
    rescue.observe_generated_atom(3, "numeric", "-0.04", "LENGTH")
    rescue.observe_generated_atom(4, "grammar", "<lv>", None)
    second = rescue.numeric_slot(5, "LENGTH", "0.039")
    assert second is None
    rescue.observe_generated_atom(5, "numeric", "0.039", "LENGTH")
    assert rescue.alignment_active is True
    assert rescue.numeric_slot(6, "LENGTH", "0.1") is None
    assert rescue.as_dict()["numeric_replacement_count"] == 1


def test_numeric_override_serializes_replacement_and_next_forward_reads_written_ids():
    predictor, model = _tiny_predictor()
    predictor.action_atoms = ["<ss>", "<sx>", "<line>", "<lv>"]
    original_encode = predictor.collator._encode_atom

    def encode(atom):
        if atom == "42.0":
            return [60, 61]
        if atom == "-0.04":
            return [62]
        return original_encode(atom)

    predictor.collator._encode_atom = encode
    with torch.no_grad():
        model.base_model.embedding.weight[60:62].fill_(5)
        model.base_model.embedding.weight[62].fill_(17)
    seen_callback = []

    def replace(position, kind, predicted):
        seen_callback.append((position, kind, predicted))
        return {
            "replacement": "-0.04",
            "replace_even_if_equal": True,
            "slot_position": 56,
            "slot_role": "start_point.x",
            "gt_value": "-0.04",
        }

    assert predictor.numeric_atom("LENGTH", numeric_override=replace) == "-0.04"
    intervention = predictor.last_numeric_intervention
    assert seen_callback == [(4, "LENGTH", "42.0")]
    assert intervention["model_subtoken_count"] == 2
    assert intervention["written_subtoken_count"] == 1
    assert intervention["written_context_subtoken_ids"] == [62]
    assert predictor.action_ids == [62]
    assert predictor.action_atoms[-1] == "-0.04"

    predictor._hidden()
    assert predictor._all_ids() == [1, 2, 62]
    assert model.seen_embeddings[0, -1].tolist() == [17.0, 17.0, 17.0, 17.0]


@pytest.mark.skipif(
    not Path(
        "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-rescue-20329-20261024/trace-B-all-aligned-scalars.json"
    ).exists(),
    reason="saved numeric-rescue B trace is unavailable",
)
def test_resume_validates_and_reuses_completed_b_trace():
    path = Path(
        "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-rescue-20329-20261024/trace-B-all-aligned-scalars.json"
    )
    trace = load_saved_intervention_trace(
        path, "all_aligned_scalars", {"after_curve": 3, "prefix_atoms": 53}
    )
    assert trace["termination"] == "closed_and_committed"
    assert trace["numeric_alignment"]["numeric_replacement_count"] == 4


def test_resume_rejects_trace_with_different_intervention_mode(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '{"seed":{"after_curve":3,"prefix_atoms":53},'
        '"qwen_cache":"off","decoder_numerics":"bf16-flash_attention_2",'
        '"grammar_runtime":"reference","numeric_intervention_mode":"first_scalar_only",'
        '"numeric_alignment":{"mode":"first_scalar_only"},"trace_file":"trace.json",'
        '"score_only":false,"generated_atoms":["<es>"],"termination":"closed_and_committed"}'
    )
    with pytest.raises(
        ValueError, match="cannot reuse saved all_aligned_scalars trace"
    ):
        load_saved_intervention_trace(
            path, "all_aligned_scalars", {"after_curve": 3, "prefix_atoms": 53}
        )


@pytest.mark.skipif(
    not all(
        path.exists()
        for path in (
            DEFAULT_BASELINE,
            DEFAULT_GT_PROBE,
            DEFAULT_MANIFEST,
            *DEFAULT_TRACES,
        )
    ),
    reason="saved sample-20329 baseline artifacts are unavailable",
)
def test_saved_baseline_metrics_reuse_only_structure_aligned_numeric_slots():
    class TokenizerAudit:
        @staticmethod
        def _encode_atom(atom):
            return [ord(char) for char in atom]

    plan = inspect_inputs(DEFAULT_MANIFEST, DEFAULT_TRACES, DEFAULT_GT_PROBE)
    result, _ = baseline_result(DEFAULT_BASELINE, plan, TokenizerAudit())
    assert result["first_model_prediction_divergence_gt"]["atom_index_zero_based"] == 56
    assert [row["slot_position"] for row in result["numeric_slots"]] == [56, 58, 60, 62]
    assert result["terminal_decision"]["semantically_comparable_to_gt_exit"] is True
    assert result["terminal_decision"]["prediction"] == "<sx>"
