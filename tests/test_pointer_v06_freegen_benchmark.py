from __future__ import annotations

import json
from pathlib import Path
import time

import pytest
import torch

from models.crs_pointercad.inference_v06 import (
    CausalDecoderV06,
    GenerationTimeout,
    InferenceTelemetry,
)
from scripts.benchmark_pointer_v06_freegen import (
    SampleTimeout,
    _result_summary,
    _sample_alarm,
    _write_report,
)
from scripts.evaluate_pointer_v06_freegen import evaluate
from scripts.probe_pointer_v06_numeric_feedback import _gt_prefix_structure_matches


def test_cpu_telemetry_counts_forwards_and_worker_stages():
    telemetry = InferenceTelemetry(torch.device("cpu"))
    with telemetry.measure("image_preprocess_seconds"):
        time.sleep(0.001)
    telemetry.record_qwen_forward(23, time.perf_counter(), None, None)
    telemetry.record_worker_call("commit", 0.3, 0.25)

    result = telemetry.as_dict()

    assert result["phase_wall_seconds"]["image_preprocess_seconds"] > 0
    assert result["qwen_forward_count"] == 1
    assert result["qwen_forward_input_tokens"] == 23
    assert result["qwen_forward_gpu_seconds"] is None
    assert result["occ_commit_state_update_parent_seconds"] == 0.3
    assert result["occ_commit_state_update_internal_seconds"] == 0.25


def test_sample_alarm_raises_a_typed_timeout():
    with pytest.raises(SampleTimeout, match="sample exceeded") as raised:
        with _sample_alarm(0.01):
            time.sleep(0.05)
    assert raised.value.failure["stage"] == "timeout"
    assert raised.value.failure["code"] == "sample_wall_time"


def test_curve_exit_comparison_allows_numeric_drift_but_rejects_grammar_drift():
    gt = ["<ss>", "<line>", "0.04", "<lv>", "0.04", "<es>"]
    descriptors = [
        {"category": "grammar"},
        {"category": "grammar"},
        {"category": "numeric"},
        {"category": "grammar"},
        {"category": "numeric"},
        {"category": "grammar"},
    ]

    assert _gt_prefix_structure_matches(
        ["<ss>", "<line>", "0.039", "<lv>", "0.038"], gt, descriptors, 0, 5
    )
    assert not _gt_prefix_structure_matches(
        ["<ss>", "<circle>", "0.039", "<lv>", "0.038"], gt, descriptors, 0, 5
    )
    assert not _gt_prefix_structure_matches(
        ["<ss>", "<line>", "<sx>", "<lv>", "0.038"], gt, descriptors, 0, 5
    )


def test_decoder_timeout_trace_retains_previous_commits_and_current_failure(tmp_path):
    class Worker:
        last_summary = {}

        def __init__(self):
            self.action_index = 0

        def request(self, operation, **payload):
            if operation == "init":
                return {"summary": {"action_index": 0, "candidate_counts": {}}}
            if operation == "begin_action":
                decision = {"category": "grammar", "choices": ["<es>"]}
                return {
                    "summary": {
                        "action_index": self.action_index,
                        "candidate_counts": {},
                    },
                    "snapshot": "snapshot",
                    "decision": decision,
                }
            if operation == "advance":
                return {"decision": None}
            if operation == "commit":
                self.action_index += 1
                self.last_summary = {"action_index": self.action_index}
                return {
                    "feature": {"type": "Sketch", "body_outputs": []},
                    "feature_id": "sketch_000001",
                }
            raise AssertionError(operation)

    class Predictor:
        decisions = []

        def __init__(self):
            self.calls = 0

        def prepare(self, images):
            assert len(images) == 8

        def start_action(self, _snapshot, _summary):
            pass

        def grammar_atom(self, choices):
            self.calls += 1
            if self.calls == 1:
                return "<es>"
            raise GenerationTimeout(0.01)

    worker = Worker()
    result = CausalDecoderV06(worker, Predictor(), max_actions=3).run(
        ["view"] * 8, tmp_path / "timeout", prefix_crs=None
    )

    assert not result.success
    assert result.failure["stage"] == "timeout"
    assert [action["committed"] for action in result.actions] == [True, False]
    trace = json.loads(Path(result.trace_path).read_text())
    assert trace["actions"][0]["committed"] is True
    assert trace["actions"][1]["failure"]["code"] == "sample_wall_time"


def test_zero_per_action_atom_limit_allows_generation_to_reach_eos(tmp_path):
    class Worker:
        last_summary = {}

        def request(self, operation, **payload):
            if operation == "init":
                return {"summary": {"action_index": 0, "candidate_counts": {}}}
            if operation == "begin_action":
                return {
                    "summary": {"action_index": 0, "candidate_counts": {}},
                    "snapshot": "snapshot",
                    "decision": {"category": "grammar", "choices": ["<sx>", "<es>"]},
                }
            if operation == "advance":
                return {
                    "decision": {"category": "grammar", "choices": ["<sx>", "<es>"]}
                }
            if operation == "commit":
                return {
                    "feature": {"type": "Sketch", "body_outputs": []},
                    "feature_id": "sketch_000001",
                }
            if operation == "export":
                return {"crs": None, "step": None, "result_bodies": []}
            raise AssertionError(operation)

    class Predictor:
        decisions = []

        def __init__(self):
            self.calls = 0

        def prepare(self, images):
            assert len(images) == 8

        def start_action(self, _snapshot, _summary):
            pass

        def grammar_atom(self, choices):
            self.calls += 1
            atom = "<es>" if self.calls == 4098 else "<sx>"
            assert atom in choices
            return atom

    result = CausalDecoderV06(
        Worker(), Predictor(), max_actions=1, max_atoms_per_action=0
    ).run(["view"] * 8, tmp_path / "unbounded-atoms", prefix_crs=None)

    assert len(result.actions[0]["atoms"]) == 4098
    assert result.actions[0]["committed"] is True
    assert result.actions[0]["atoms"][-1] == "<es>"
    assert result.failure["code"] == "max_actions"
    trace = json.loads(Path(result.trace_path).read_text())
    assert trace["actions"][0]["committed"] is True
    assert trace["actions"][0]["atoms"][-1] == "<es>"


def test_geometry_evaluator_records_missing_ground_truth_without_aborting_batch(
    tmp_path,
):
    result = evaluate(
        {
            "sample_id": "missing",
            "mode": "image_to_cad",
            "gt_crs": str(tmp_path / "missing-crs.json"),
            "gt_step": str(tmp_path / "missing.step"),
            "crs_path": None,
            "step_path": None,
        }
    )
    assert result["geometry_failure"].startswith("ground_truth_crs/FileNotFoundError:")
    assert result["iou_3d_raw_coordinate"] is None


def test_direct_coordinate_same_step_iou_and_partial_crs_family_metrics(tmp_path):
    cq = pytest.importorskip("cadquery")
    step = tmp_path / "same.step"
    cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step), exportType="STEP")
    crs = tmp_path / "same-crs.json"
    document = {
        "features": {"feature_000001": {"type": "Sketch"}},
        "sequence": [{"feature": "feature_000001"}],
        "result_bodies": [{"body": "body_000001"}],
    }
    crs.write_text(json.dumps(document))
    result = evaluate(
        {
            "sample_id": "same",
            "mode": "image_to_cad",
            "gt_crs": str(crs),
            "gt_step": str(step),
            "crs_path": str(crs),
            "step_path": str(step),
        }
    )
    assert result["generated_step_valid"] is True
    assert result["iou_3d_raw_coordinate"] == pytest.approx(1.0)
    assert result["family_sequence_edit_distance"] == 0
    assert result["body_count_delta"] == 0

    partial = evaluate(
        {
            "sample_id": "partial",
            "mode": "image_to_cad",
            "gt_crs": str(crs),
            "gt_step": str(step),
            "crs_path": str(crs),
            "step_path": None,
        }
    )
    assert partial["family_sequence_edit_distance"] == 0
    assert partial["body_count_delta"] == 0
    assert partial["geometry_failure"] == "generated_step_unavailable_for_iou"


def test_report_keeps_failed_samples_in_completion_and_geometry_denominators(tmp_path):
    complete = {
        "sample_id": "sample-a",
        "mode": "image_to_cad",
        "complete_success": True,
        "valid_partial": False,
        "failed_before_first_new_action_commit": False,
        "committed_new_actions": 1,
        "generated_action_count": 1,
        "generated_atom_count": 4,
        "termination_reason": "predicted_em",
        "failure_stage": None,
        "failure_code": None,
        "warm_generation_seconds": 12.0,
        "cold_end_to_end_seconds": 45.0,
        "latency_per_generated_action_seconds": 12.0,
        "latency_per_generated_atom_seconds": 3.0,
        "gpu_peak_allocated_bytes": 100,
        "gpu_peak_reserved_bytes": 200,
        "trace_path": "/tmp/run/sample-a/image_to_cad/generation-trace.json",
        "timings": {
            "qwen_forward_count": 2,
            "qwen_forward_input_tokens": 30,
            "qwen_forward_gpu_seconds": 0.5,
            "generated_qwen_subtokens": 12,
            "cad_worker_startup_seconds": 1.0,
            "phase_wall_seconds": {"vision_encode_seconds": 2.0},
        },
    }
    failed = {
        "sample_id": "sample-b",
        "mode": "image_to_cad",
        "complete_success": False,
        "valid_partial": False,
        "failed_before_first_new_action_commit": True,
        "committed_new_actions": 0,
        "generated_action_count": 0,
        "generated_atom_count": 0,
        "termination_reason": "prediction_or_grammar_failure",
        "failure_stage": "model",
        "failure_code": "nonfinite_grammar",
        "warm_generation_seconds": 4.0,
        "cold_end_to_end_seconds": None,
        "latency_per_generated_action_seconds": None,
        "latency_per_generated_atom_seconds": None,
        "gpu_peak_allocated_bytes": 90,
        "gpu_peak_reserved_bytes": 180,
        "trace_path": None,
        "timings": {},
    }
    geometry = [
        {
            "sample_id": "sample-a",
            "mode": "image_to_cad",
            "generated_step_valid": True,
            "iou_3d_raw_coordinate": 0.5,
            "family_sequence_edit_distance": 3,
            "body_count_delta": 0,
        },
        {
            "sample_id": "sample-b",
            "mode": "image_to_cad",
            "generated_step_valid": False,
            "iou_3d_raw_coordinate": None,
            "family_sequence_edit_distance": None,
            "body_count_delta": None,
        },
    ]

    summary = _result_summary([complete, failed], geometry, {"gpu_name": "test"})
    report_path = tmp_path / "report.md"
    _write_report(report_path, summary)

    mode = summary["modes"]["image_to_cad"]
    assert mode["complete_valid_count"] == 1
    assert mode["failed_before_first_new_action_commit_count"] == 1
    assert mode["geometry_iou_3d_numerator"] == 1
    assert mode["geometry_iou_3d_denominator"] == 2
    assert mode["failure_stage_code_counts"] == {"model/nonfinite_grammar": 1}
    assert json.loads(json.dumps(summary))["records"] == 2
    report = report_path.read_text()
    assert "1/2" in report
    assert "model/nonfinite_grammar" in report
