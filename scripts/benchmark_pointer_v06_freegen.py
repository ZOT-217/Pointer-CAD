#!/usr/bin/env python3
"""Run real-checkpoint v0.6 smoke or fixed-E1 free-generation measurements."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

SCRIPT_STARTED = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoProcessor

from models.crs_pointercad.images import Zero2CADArrowImageProvider
from models.crs_pointercad.inference_v06 import (
    GenerationFailure,
    GenerationTimeout as SampleTimeout,
    InferenceTelemetry,
    ModelPredictorV06,
    continue_from_state,
    image_to_cad,
)
from scripts.infer_pointer_v06 import load_model
from scripts.pointer_v05_scaleup_common import MODEL


DEFAULT_CHECKPOINT = Path(
    "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/"
    "training/train2k-ddp2-owner-state-context/step-00010966.pt"
)
DEFAULT_B3 = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
)
DEFAULT_CAD_PYTHON = Path("/root/miniconda/envs/cadquery2crs/bin/python")
DEFAULT_MANIFEST = ROOT / "benchmarks/pointer_v06_freegen_20261023/manifest.json"
SAMPLE_20329 = Path(
    "/mnt/aoss/zero2cad-train-20261019-A-0001/dataset/train/"
    "ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__20329__"
    "c951c0fd-5585-d9f3-2fe4-cc0e6f0f6a6e"
)


def _json_line(stream, value):
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()


def _percentile(values, quantile):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return None
    return values[max(0, math.ceil(quantile * len(values)) - 1)]


def _distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": _percentile(values, 0.9),
    }


def _gpu_metadata(device):
    metadata = {
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            {
                "gpu_name": properties.name,
                "gpu_total_memory_bytes": properties.total_memory,
                "gpu_compute_capability": list(
                    torch.cuda.get_device_capability(device)
                ),
            }
        )
    return metadata


def _load(checkpoint, device):
    started = time.perf_counter()
    model, labels, step = load_model(checkpoint, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model_seconds = time.perf_counter() - started
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    processor_seconds = time.perf_counter() - started
    return (
        model,
        labels,
        processor,
        step,
        {
            "checkpoint_model_load_seconds": model_seconds,
            "processor_load_seconds": processor_seconds,
            "checkpoint_model_processor_load_seconds": model_seconds
            + processor_seconds,
        },
    )


def _materialize_arrow_images(provider, row, destination):
    started = time.perf_counter()
    images = provider.images_for(row["identity"])
    destination.mkdir(parents=True, exist_ok=False)
    paths = []
    for index, image in enumerate(images):
        path = destination / f"view_{index:02d}.png"
        image.save(path, format="PNG")
        paths.append(path)
    if len(paths) != 8:
        raise ValueError("fixed E1 row did not yield exactly eight images")
    return paths, time.perf_counter() - started


def _valid_file(path):
    return bool(path and Path(path).is_file() and Path(path).stat().st_size > 0)


def _benchmark_inputs(row, providers, destination):
    for name in ("gt_crs", "gt_step"):
        if not _valid_file(row[name]):
            raise FileNotFoundError(f"{name}: {row[name]}")
    count = len(json.loads(Path(row["gt_crs"]).read_text(encoding="utf-8"))["sequence"])
    if count != row["gt_action_count"] or not 0 < row["prefix_actions"] < count:
        raise ValueError(
            f"{row['sample_id']}: inconsistent action count or no future action after prefix"
        )
    key = (row["image_index"], row["arrow_root"])
    if key not in providers:
        providers[key] = Zero2CADArrowImageProvider(*key)
    return _materialize_arrow_images(providers[key], row, destination)


def _fallback_rows(manifest):
    selection = json.loads(
        Path(manifest["selection_source"]).read_text(encoding="utf-8")
    )
    validation = {item["identity"][1]: item for item in selection["validation_records"]}
    excluded = {tuple(item["identity"]) for item in selection["records"]}
    crs_root = Path(
        "/mnt/afs/L202500475/outputs/data/corpus/stage2-expanded9k-v1/NATURAL_CLEAN"
    )
    experiment_root = Path(manifest["selection_source"]).parent
    rows = []
    for sample_id in manifest.get("fallback_sample_ids", ()):
        source = validation[sample_id]
        identity = source["identity"]
        if tuple(identity) in excluded:
            raise ValueError(f"fallback {sample_id} overlaps training identities")
        action_count = source["actions"]
        if action_count < 2:
            raise ValueError(f"fallback {sample_id} has no continuation action")
        rows.append(
            {
                "sample_id": sample_id,
                "identity": identity,
                "gt_action_count": action_count,
                "gt_pointer_count": source["pointers"],
                "record_id": source["record_id"],
                "image_index": source["image_index"],
                "arrow_root": source["arrow_root"],
                "gt_crs": str(
                    crs_root.joinpath(identity[0], identity[1], identity[2], "crs.json")
                ),
                "gt_step": str(
                    Path(source["native_record"]).parent / "current-execution.step"
                ),
                "prefix_actions": min(2, action_count - 1),
                "source_overlay": str(experiment_root / source["overlay"]),
            }
        )
    return rows


def _asset_failure_record(row, mode, checkpoint, step, message):
    return {
        "sample_id": row["sample_id"],
        "identity": row["identity"],
        "mode": mode,
        "checkpoint": str(checkpoint),
        "global_step": step,
        "gt_crs": row["gt_crs"],
        "gt_step": row["gt_step"],
        "prefix_actions": row["prefix_actions"] if mode == "continue_from_state" else 0,
        "gt_feedback_used": False,
        "supervision_sidecar_used": False,
        "status": "asset_missing",
        "complete_success": False,
        "valid_partial": False,
        "failed_before_first_new_action_commit": True,
        "termination_reason": "asset_missing",
        "failure_stage": "input_assets",
        "failure_code": "asset_unavailable",
        "failure": {
            "stage": "input_assets",
            "code": "asset_unavailable",
            "message": message,
        },
        "warm_generation_seconds": None,
        "cold_end_to_end_seconds": None,
        "committed_new_actions": 0,
        "completed_actions_including_prefix": 0,
        "generated_action_count": 0,
        "generated_atom_count": 0,
        "latency_per_generated_action_seconds": None,
        "latency_per_generated_atom_seconds": None,
        "gpu_peak_allocated_bytes": None,
        "gpu_peak_reserved_bytes": None,
        "trace_path": None,
        "timings": {},
    }


def _prepare_benchmark_row(
    row, fallback_rows, used_fallbacks, selected_ids, providers, output_dir
):
    events = []
    candidates = [row] + [
        item
        for item in fallback_rows
        if item["sample_id"] not in selected_ids
        and item["sample_id"] not in used_fallbacks
    ]
    for candidate in candidates:
        if candidate is not row:
            used_fallbacks.add(candidate["sample_id"])
        try:
            images, seconds = _benchmark_inputs(
                candidate, providers, output_dir / "inputs" / candidate["sample_id"]
            )
        except (OSError, ValueError, KeyError) as exc:
            events.append(
                {
                    "requested_sample_id": row["sample_id"],
                    "unavailable_sample_id": candidate["sample_id"],
                    "error_type": type(exc).__name__,
                    "reason": str(exc),
                }
            )
            continue
        if candidate is not row:
            events.append(
                {
                    "requested_sample_id": row["sample_id"],
                    "replacement_sample_id": candidate["sample_id"],
                }
            )
            candidate = {**candidate, "replacement_for": row["sample_id"]}
        return candidate, images, seconds, events
    return None, [], 0.0, events


def _sample_alarm(seconds):
    class Alarm:
        def __enter__(self):
            if not hasattr(signal, "setitimer"):
                raise RuntimeError("per-sample timeout requires Unix interval timers")
            self.previous_handler = signal.getsignal(signal.SIGALRM)
            self.previous_timer = signal.getitimer(signal.ITIMER_REAL)

            def timed_out(_signum, _frame):
                raise SampleTimeout(seconds)

            signal.signal(signal.SIGALRM, timed_out)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            return self

        def __exit__(self, *_exc):
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.previous_handler)
            if self.previous_timer[0] > 0:
                signal.setitimer(signal.ITIMER_REAL, *self.previous_timer)

    return Alarm()


def _run_request(
    *,
    mode,
    row,
    images,
    output,
    model,
    processor,
    labels,
    args,
    device,
    checkpoint_step,
    materialization_seconds,
    first_result,
):
    telemetry = InferenceTelemetry(device)
    baseline_allocated = baseline_reserved = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    failure = None
    result = None
    predictor = None
    completed_actions = 0
    try:
        predictor = ModelPredictorV06(
            model,
            processor,
            labels,
            max_qwen_tokens=args.max_qwen_tokens,
            telemetry=telemetry,
            use_cache=args.qwen_cache == "action",
            diagnose_sketch=args.diagnose_sketch,
        )
        with _sample_alarm(args.sample_timeout_seconds):
            common = {
                "predictor": predictor,
                "cad_python": args.cad_python,
                "b3_source": args.b3_source,
                "max_actions": args.max_actions,
                "max_atoms_per_action": args.max_atoms_per_action,
                "telemetry": telemetry,
                "grammar_runtime": args.grammar_runtime,
            }
            if mode == "image_to_cad":
                result = image_to_cad(images, output, **common)
            else:
                result = continue_from_state(
                    images,
                    row["gt_crs"],
                    output,
                    prefix_actions=row["prefix_actions"],
                    **common,
                )
    except GenerationFailure as exc:
        failure = exc.as_dict()
    except SampleTimeout as exc:
        failure = exc.failure
    except Exception as exc:
        failure = {
            "stage": "runner",
            "code": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(limit=12),
        }
    actions = list(result.actions) if result is not None else []
    if result is not None:
        completed_actions = result.last_committed_state.get("action_index", 0)
    trace_path = (
        result.trace_path if result else str(output / "generation-failure.json")
    )
    if result is None and failure is not None:
        # Keep committed actions from the last durable trace even for a Python
        # implementation exception. The exception itself remains a runner failure.
        snapshot_trace = output / "generation-trace.json"
        if snapshot_trace.is_file():
            snapshot = json.loads(snapshot_trace.read_text(encoding="utf-8"))
            actions = snapshot.get("actions", [])
            completed_actions = snapshot.get("last_committed_state", {}).get(
                "action_index", 0
            )
            if actions and predictor is not None:
                actions[-1]["predictor_trace"] = predictor.decisions
                actions[-1]["atoms"] = list(predictor.action_atoms)
            trace_path = str(snapshot_trace)
        failure_trace = output / "generation-failure.json"
        failure_trace.write_text(
            json.dumps(
                {
                    "sample_id": row["sample_id"],
                    "mode": mode,
                    "failure": failure,
                    "gt_feedback_used": False,
                    "supervision_sidecar_used": False,
                    "last_durable_trace": trace_path,
                    "actions": actions,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    request_failure = failure or (
        dict(result.failure) if result and result.failure else None
    )
    timed_out = bool(request_failure and request_failure.get("stage") == "timeout")
    if device.type == "cuda" and not timed_out:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    cold_elapsed = time.perf_counter() - SCRIPT_STARTED if first_result else None
    timings = telemetry.as_dict(synchronize_cuda=not timed_out)
    timings["generated_qwen_subtokens"] = getattr(predictor, "generated_subtokens", 0)
    timings["text_generated_qwen_subtokens"] = getattr(
        predictor, "text_generated_subtokens", 0
    )
    committed = sum(bool(action.get("committed")) for action in actions)
    atoms = sum(len(action.get("atoms", ())) for action in actions)
    complete_valid = bool(
        result
        and result.success
        and _valid_file(result.crs_path)
        and _valid_file(result.step_path)
    )
    partial_valid = bool(
        result
        and not result.success
        and _valid_file(result.crs_path)
        and Path(result.crs_path).name == "partial-crs.json"
        and _valid_file(result.step_path)
    )
    failure = request_failure
    predicted_em = any("<em>" in action.get("atoms", ()) for action in actions)
    termination = (
        "predicted_em"
        if complete_valid
        else "timeout"
        if failure and failure.get("stage") == "timeout"
        else "external_length_limit"
        if failure
        and failure.get("code")
        in {
            "max_actions",
            "max_atoms_per_action",
            "max_qwen_tokens",
            "text_termination",
        }
        else "execution_failure"
        if failure
        and failure.get("stage")
        in {"execution", "semantic_validation", "selection_resolution"}
        else "worker_failure"
        if failure and failure.get("stage") in {"cad_worker", "cad_worker_init"}
        else "runner_failure"
        if failure and failure.get("stage") == "runner"
        else "prediction_or_grammar_failure"
        if failure
        else "invalid_or_missing_export"
    )
    record = {
        "sample_id": row["sample_id"],
        "identity": row["identity"],
        "mode": mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": checkpoint_step,
        "max_actions": args.max_actions,
        "max_atoms_per_action": args.max_atoms_per_action,
        "max_qwen_tokens": args.max_qwen_tokens,
        "decoding": "greedy_argmax",
        "sample_timeout_seconds": args.sample_timeout_seconds,
        "qwen_cache": args.qwen_cache,
        "grammar_runtime": args.grammar_runtime,
        "diagnose_sketch": args.diagnose_sketch,
        "gt_feedback_used": False,
        "supervision_sidecar_used": False,
        "gt_action_count": row["gt_action_count"],
        "gt_crs": row["gt_crs"],
        "gt_step": row["gt_step"],
        "prefix_actions": row["prefix_actions"] if mode == "continue_from_state" else 0,
        "generated_action_count": len(actions),
        "committed_new_actions": committed,
        "completed_actions_including_prefix": completed_actions,
        "generated_atom_count": atoms,
        "generated_line_count": sum(
            action.get("atoms", []).count("<line>") for action in actions
        ),
        "first_action_closed": bool(actions and "<es>" in actions[0].get("atoms", [])),
        "first_action_commit_attempted": bool(
            actions and actions[0].get("commit_attempted")
        ),
        "first_action_committed": bool(actions and actions[0].get("committed")),
        "model_predicted_em": predicted_em,
        "failed_before_first_new_action_commit": bool(
            not complete_valid and committed == 0
        ),
        "complete_success": complete_valid,
        "valid_partial": partial_valid,
        "termination_reason": termination,
        "failure_stage": failure.get("stage") if failure else None,
        "failure_code": failure.get("code") if failure else None,
        "failure": failure,
        "crs_path": result.crs_path if result else None,
        "step_path": result.step_path if result else None,
        "trace_path": trace_path,
        "warm_generation_seconds": elapsed,
        "cold_end_to_end_seconds": cold_elapsed,
        "input_image_materialization_seconds": materialization_seconds,
        "latency_per_generated_action_seconds": elapsed / len(actions)
        if actions
        else None,
        "latency_per_committed_new_action_seconds": elapsed / committed
        if committed
        else None,
        "latency_per_generated_atom_seconds": elapsed / atoms if atoms else None,
        "gpu_baseline_allocated_bytes": baseline_allocated,
        "gpu_baseline_reserved_bytes": baseline_reserved,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
        "timings": timings,
    }
    predictor_decisions = [
        decision
        for action in actions
        for decision in action.get("predictor_trace", ())
        if isinstance(decision, dict)
    ]
    record["smoke_checks"] = {
        "checkpoint_model_processor_loaded": True,
        "vision_forward_succeeded": telemetry.vision_forward_count == 1,
        "native_state_encoding_succeeded": telemetry.native_action_count > 0,
        "qwen_forward_succeeded": telemetry.qwen_forward_count > 0,
        "grammar_prediction_decisions": sum(
            item.get("category") == "grammar" for item in predictor_decisions
        ),
        "typed_pointer_prediction_decisions": sum(
            item.get("category") == "typed_pointer" for item in predictor_decisions
        ),
        "numeric_prediction_decisions": sum(
            item.get("category") in {"numeric", "record"}
            for item in predictor_decisions
        ),
        "at_least_one_new_action_committed": committed > 0,
        "nonempty_crs_step_export": complete_valid or partial_valid,
    }
    return record


def _result_summary(records, geometry_records, runtime):
    summary = {
        "schema": "pointer-v06-freegen-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_environment": runtime,
        "records": len(records),
        "modes": {},
    }
    geometry_by_key = {(row["sample_id"], row["mode"]): row for row in geometry_records}
    for mode in sorted({row["mode"] for row in records}):
        rows = [row for row in records if row["mode"] == mode]
        complete = [row for row in rows if row["complete_success"]]
        failed = [row for row in rows if not row["complete_success"]]
        partial = [row for row in rows if row["valid_partial"]]
        action_counts = [row["committed_new_actions"] for row in rows]
        generated_actions = [row["generated_action_count"] for row in rows]
        atoms = [row["generated_atom_count"] for row in rows]
        latency = [row["warm_generation_seconds"] for row in rows]
        geometry = [geometry_by_key.get((row["sample_id"], mode), {}) for row in rows]
        ious = [
            item.get("iou_3d_raw_coordinate")
            for item in geometry
            if item.get("iou_3d_raw_coordinate") is not None
        ]
        failure_counts = Counter(
            f"{row['failure_stage']}/{row['failure_code']}"
            for row in failed
            if row["failure_stage"] or row["failure_code"]
        )
        termination_counts = Counter(row["termination_reason"] for row in rows)
        warm_success = [row["warm_generation_seconds"] for row in complete]
        warm_failure = [row["warm_generation_seconds"] for row in failed]
        phase_names = sorted(
            {
                name
                for row in rows
                for name in row.get("timings", {}).get("phase_wall_seconds", {})
            }
        )
        phase_means = {
            name: statistics.fmean(
                row.get("timings", {}).get("phase_wall_seconds", {}).get(name, 0.0)
                for row in rows
            )
            for name in phase_names
        }

        def timing_mean(name):
            values = [
                row.get("timings", {}).get(name)
                for row in rows
                if row.get("timings", {}).get(name) is not None
            ]
            return statistics.fmean(values) if values else None

        summary["modes"][mode] = {
            "sample_count": len(rows),
            "complete_valid_count": len(complete),
            "valid_partial_count": len(partial),
            "failed_before_first_new_action_commit_count": sum(
                row["failed_before_first_new_action_commit"] for row in rows
            ),
            "committed_new_actions_total": sum(action_counts),
            "committed_new_actions_mean_per_sample": statistics.fmean(action_counts)
            if rows
            else None,
            "completed_actions_including_prefix_mean": statistics.fmean(
                row.get(
                    "completed_actions_including_prefix",
                    row["committed_new_actions"] + row.get("prefix_actions", 0),
                )
                for row in rows
            )
            if rows
            else None,
            "generated_action_count_mean": statistics.fmean(generated_actions)
            if rows
            else None,
            "generated_atom_count_mean": statistics.fmean(atoms) if rows else None,
            "generated_line_count_mean": statistics.fmean(
                row.get("generated_line_count", 0) for row in rows
            )
            if rows
            else None,
            "first_action_closed_count": sum(
                bool(row.get("first_action_closed")) for row in rows
            ),
            "first_action_committed_count": sum(
                bool(row.get("first_action_committed")) for row in rows
            ),
            "termination_reasons": dict(sorted(termination_counts.items())),
            "failure_stage_code_counts": dict(sorted(failure_counts.items())),
            "warm_latency_seconds": _distribution(latency),
            "warm_latency_successful_seconds": _distribution(warm_success),
            "warm_latency_failed_seconds": _distribution(warm_failure),
            "phase_wall_seconds_mean": phase_means,
            "runtime_stage_mean_seconds": {
                "cad_worker_startup": timing_mean("cad_worker_startup_seconds"),
                "cad_worker_prefix_init_parent": timing_mean(
                    "cad_worker_init_prefix_parent_seconds"
                ),
                "cad_worker_prefix_init_internal": timing_mean(
                    "cad_worker_init_prefix_internal_seconds"
                ),
                "image_preprocessing": phase_means.get("image_preprocess_seconds"),
                "vision_encoding": phase_means.get("vision_encode_seconds"),
                "native_uvnet_encoding": phase_means.get("native_uvnet_encode_seconds"),
                "state_embedding_preparation": phase_means.get(
                    "state_embeddings_prepare_seconds"
                ),
                "qwen_forward_gpu": timing_mean("qwen_forward_gpu_seconds"),
                "qwen_forward_host": timing_mean("qwen_forward_host_seconds"),
                "predictor_decision_host": phase_means.get("prediction_host_seconds"),
                "grammar_binding_worker_parent": timing_mean(
                    "grammar_binding_worker_parent_seconds"
                ),
                "grammar_binding_worker_internal": timing_mean(
                    "grammar_binding_worker_internal_seconds"
                ),
                "occ_commit_state_update_parent": timing_mean(
                    "occ_commit_state_update_parent_seconds"
                ),
                "occ_commit_state_update_internal": timing_mean(
                    "occ_commit_state_update_internal_seconds"
                ),
                "crs_step_export_parent": timing_mean("crs_step_export_parent_seconds"),
                "crs_step_export_internal": timing_mean(
                    "crs_step_export_internal_seconds"
                ),
            },
            "cold_end_to_end_first_result_seconds": next(
                (
                    row["cold_end_to_end_seconds"]
                    for row in rows
                    if row["cold_end_to_end_seconds"] is not None
                ),
                None,
            ),
            "latency_per_generated_action_seconds": _distribution(
                [row["latency_per_generated_action_seconds"] for row in rows]
            ),
            "latency_per_generated_atom_seconds": _distribution(
                [row["latency_per_generated_atom_seconds"] for row in rows]
            ),
            "latency_per_committed_new_action_seconds": _distribution(
                [row.get("latency_per_committed_new_action_seconds") for row in rows]
            ),
            "gpu_peak_allocated_bytes_max": max(
                (
                    row["gpu_peak_allocated_bytes"]
                    for row in rows
                    if row["gpu_peak_allocated_bytes"] is not None
                ),
                default=None,
            ),
            "gpu_peak_reserved_bytes_max": max(
                (
                    row["gpu_peak_reserved_bytes"]
                    for row in rows
                    if row["gpu_peak_reserved_bytes"] is not None
                ),
                default=None,
            ),
            "qwen_forward_count_total": sum(
                row["timings"].get("qwen_forward_count", 0) for row in rows
            ),
            "qwen_forward_input_tokens_total": sum(
                row["timings"].get("qwen_forward_input_tokens", 0) for row in rows
            ),
            "qwen_forward_context_tokens_total": sum(
                row["timings"].get("qwen_forward_context_tokens", 0) for row in rows
            ),
            "qwen_forward_gpu_seconds_total": (
                sum(
                    row["timings"]["qwen_forward_gpu_seconds"]
                    for row in rows
                    if row["timings"].get("qwen_forward_gpu_seconds") is not None
                )
                if any(
                    row["timings"].get("qwen_forward_gpu_seconds") is not None
                    for row in rows
                )
                else None
            ),
            "serialized_generated_qwen_subtokens_total": sum(
                row["timings"].get("generated_qwen_subtokens") or 0 for row in rows
            ),
            "text_lm_selected_subtokens_total": sum(
                row["timings"].get("text_generated_qwen_subtokens") or 0 for row in rows
            ),
            "geometry_samples_with_step": sum(
                bool(item.get("generated_step_valid")) for item in geometry
            ),
            "geometry_iou_3d_mean_over_valid_steps": statistics.fmean(ious)
            if ious
            else None,
            "geometry_iou_3d_numerator": len(ious),
            "geometry_iou_3d_denominator": len(rows),
            "geometry_family_sequence_edit_distance_mean": statistics.fmean(
                item["family_sequence_edit_distance"]
                for item in geometry
                if item.get("family_sequence_edit_distance") is not None
            )
            if any(
                item.get("family_sequence_edit_distance") is not None
                for item in geometry
            )
            else None,
            "geometry_family_sequence_metric_numerator": sum(
                item.get("family_sequence_edit_distance") is not None
                for item in geometry
            ),
            "geometry_family_sequence_metric_denominator": len(rows),
            "geometry_exact_body_count_matches": sum(
                item.get("body_count_delta") == 0
                for item in geometry
                if item.get("body_count_delta") is not None
            ),
            "geometry_body_count_metric_numerator": sum(
                item.get("body_count_delta") is not None for item in geometry
            ),
            "geometry_body_count_metric_denominator": len(rows),
            "trace_paths": [row["trace_path"] for row in rows if row.get("trace_path")],
            "qwen_forward_input_positions_per_gpu_second": (
                sum(
                    row["timings"].get("qwen_forward_input_tokens") or 0 for row in rows
                )
                / sum(
                    row["timings"].get("qwen_forward_gpu_seconds") or 0.0
                    for row in rows
                )
                if any(
                    row["timings"].get("qwen_forward_gpu_seconds") is not None
                    for row in rows
                )
                and sum(
                    row["timings"].get("qwen_forward_gpu_seconds") or 0.0
                    for row in rows
                )
                > 0
                else None
            ),
        }
        gpu_seconds = summary["modes"][mode]["qwen_forward_gpu_seconds_total"]
        serialized_subtokens = summary["modes"][mode][
            "serialized_generated_qwen_subtokens_total"
        ]
        selected_text_subtokens = summary["modes"][mode][
            "text_lm_selected_subtokens_total"
        ]
        summary["modes"][mode]["serialized_action_subtokens_per_gpu_second"] = (
            serialized_subtokens / gpu_seconds
            if gpu_seconds and gpu_seconds > 0
            else None
        )
        summary["modes"][mode]["text_lm_selected_subtokens_per_gpu_second"] = (
            selected_text_subtokens / gpu_seconds
            if gpu_seconds and gpu_seconds > 0
            else None
        )
        for label, predicate in (
            ("complete", "complete_success"),
            ("partial", "valid_partial"),
        ):
            values = [
                geometry_by_key.get((row["sample_id"], mode), {}).get(
                    "iou_3d_raw_coordinate"
                )
                for row in rows
                if row[predicate]
            ]
            measured = [value for value in values if value is not None]
            summary["modes"][mode][f"{label}_iou_3d"] = {
                "mean": statistics.fmean(measured) if measured else None,
                "measured_n": len(measured),
                "eligible_n": len(values),
                "all_runs_n": len(rows),
            }
    return summary


def _write_report(path, summary):
    modes = summary["modes"]
    lines = [
        "# B+ v0.6 Free-Generation Benchmark",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "This report summarizes actual runner results. A null value means that the run did not produce the required artifact or measurement.",
        "",
        "## Completion and Geometry",
        "",
        "| Mode | Complete | Valid partial | Failed before first commit | New commits | Mean completed actions incl. prefix | Mean generated actions | Raw 3D IoU (n/all) | Family sequence edit (n/all) | Exact body-count match (n/all) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    format_seconds = lambda value: f"{value:.2f}" if value is not None else "n/a"
    for mode, row in modes.items():
        lines.append(
            f"| `{mode}` | {row['complete_valid_count']}/{row['sample_count']} | "
            f"{row['valid_partial_count']}/{row['sample_count']} | "
            f"{row['failed_before_first_new_action_commit_count']}/{row['sample_count']} | "
            f"{row['committed_new_actions_total']} ({row['committed_new_actions_mean_per_sample'] or 0:.2f}/sample) | "
            f"{row['completed_actions_including_prefix_mean']:.2f} | "
            f"{row['generated_action_count_mean'] or 0:.2f} | "
            f"{row['geometry_iou_3d_mean_over_valid_steps'] if row['geometry_iou_3d_mean_over_valid_steps'] is not None else 'n/a'} "
            f"({row['geometry_iou_3d_numerator']}/{row['geometry_iou_3d_denominator']}) | "
            f"{row['geometry_family_sequence_edit_distance_mean'] if row['geometry_family_sequence_edit_distance_mean'] is not None else 'n/a'} "
            f"({row['geometry_family_sequence_metric_numerator']}/{row['geometry_family_sequence_metric_denominator']}) | "
            f"{row['geometry_exact_body_count_matches']}/{row['geometry_body_count_metric_denominator']} |"
        )
    lines.extend(
        [
            "",
            "3D IoU uses direct OCC Boolean volume intersection/union in the original STEP coordinate frame. No translation, rotation, scale normalization, or best-fit alignment is applied. The denominator includes every run for each mode; the numerator includes runs with a valid generated STEP and computable Boolean result.",
            "",
            "| Mode | Complete CAD IoU (measured/eligible/all) | Partial CAD IoU (measured/eligible/all) |",
            "|---|---:|---:|",
        ]
    )
    for mode, row in modes.items():
        values = []
        for name in ("complete_iou_3d", "partial_iou_3d"):
            metric = row[name]
            values.append(
                f"{format_seconds(metric['mean'])} "
                f"({metric['measured_n']}/{metric['eligible_n']}/{metric['all_runs_n']})"
            )
        lines.append(f"| `{mode}` | {' | '.join(values)} |")
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            "| Mode | Cold to first result (s) | Warm mean / median / p90 (s) | Success mean (s) | Failure mean (s) | Per generated action (s) | Per generated atom (s) | Qwen forwards / input positions | Qwen GPU time (s) | Input positions / GPU s | Serialized action subtokens / GPU s | LM TEXT subtokens / GPU s | Peak allocated / reserved (GiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, row in modes.items():
        warm = row["warm_latency_seconds"]
        success = row["warm_latency_successful_seconds"]["mean"]
        failed_mean = row["warm_latency_failed_seconds"]["mean"]
        per_action = row["latency_per_generated_action_seconds"]
        per_atom = row["latency_per_generated_atom_seconds"]
        allocated = row["gpu_peak_allocated_bytes_max"]
        reserved = row["gpu_peak_reserved_bytes_max"]
        gib = 1024**3
        cold = row["cold_end_to_end_first_result_seconds"]
        qwen_rate = row["qwen_forward_input_positions_per_gpu_second"]
        action_subtoken_rate = row["serialized_action_subtokens_per_gpu_second"]
        text_subtoken_rate = row["text_lm_selected_subtokens_per_gpu_second"]
        qwen_gpu_seconds = row["qwen_forward_gpu_seconds_total"]
        peak = (
            f"{allocated / gib:.2f} / {reserved / gib:.2f}"
            if allocated is not None and reserved is not None
            else "n/a"
        )
        lines.append(
            f"| `{mode}` | {format_seconds(cold)} | "
            f"{format_seconds(warm['mean'])} / {format_seconds(warm['median'])} / {format_seconds(warm['p90'])} | "
            f"{format_seconds(success)} | {format_seconds(failed_mean)} | "
            f"{format_seconds(per_action['mean'])} | {format_seconds(per_atom['mean'])} | "
            f"{row['qwen_forward_count_total']} / {row['qwen_forward_input_tokens_total']} | "
            f"{format_seconds(qwen_gpu_seconds)} | {format_seconds(qwen_rate)} | "
            f"{format_seconds(action_subtoken_rate)} | {format_seconds(text_subtoken_rate)} | {peak} |"
        )
    lines.extend(
        [
            "",
            "Stage timing averages in seconds per request:",
            "",
            "| Mode | Worker startup | Prefix init parent / worker | Image prep | Vision | Native UV-Net | State prep | Qwen GPU / host | Prediction host | Grammar IPC / worker | OCC commit IPC / worker | Export IPC / worker |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, row in modes.items():
        stage = row["runtime_stage_mean_seconds"]
        columns = (
            "cad_worker_startup",
            "cad_worker_prefix_init_parent",
            "cad_worker_prefix_init_internal",
            "image_preprocessing",
            "vision_encoding",
            "native_uvnet_encoding",
            "state_embedding_preparation",
            "qwen_forward_gpu",
            "qwen_forward_host",
            "predictor_decision_host",
            "grammar_binding_worker_parent",
            "grammar_binding_worker_internal",
            "occ_commit_state_update_parent",
            "occ_commit_state_update_internal",
            "crs_step_export_parent",
            "crs_step_export_internal",
        )
        values = [stage.get(name) for name in columns]
        lines.append(
            f"| `{mode}` | {format_seconds(values[0])} | "
            f"{format_seconds(values[1])} / {format_seconds(values[2])} | "
            f"{format_seconds(values[3])} | {format_seconds(values[4])} | "
            f"{format_seconds(values[5])} | {format_seconds(values[6])} | "
            f"{format_seconds(values[7])} / {format_seconds(values[8])} | {format_seconds(values[9])} | "
            f"{format_seconds(values[10])} / {format_seconds(values[11])} | "
            f"{format_seconds(values[12])} / {format_seconds(values[13])} | "
            f"{format_seconds(values[14])} / {format_seconds(values[15])} |"
        )
    lines.extend(
        [
            "",
            "The batch process loads the checkpoint and Processor once. Cold end-to-end latency is reported only for the first result in that process; all per-sample warm latencies include image/Vision encoding, CAD worker setup, Prefix reconstruction, model prediction, CAD commits, and final or partial export. Qwen Forward GPU time is summed from CUDA Events without per-token synchronization. Input positions per GPU second and serialized action subtokens per GPU second are separate from generated CAD Actions/s and Grammar Atoms/s. Per-action and per-atom latency use distinct generated-operation counts. With eight samples, mean, median and p90 are descriptive statistics.",
            "",
            "## Failure Breakdown",
            "",
        ]
    )
    for mode, row in modes.items():
        lines.append(
            f"`{mode}`: termination `{json.dumps(row['termination_reasons'], sort_keys=True)}`; "
            f"stage/code `{json.dumps(row['failure_stage_code_counts'], sort_keys=True)}`."
        )
    lines.extend(["", "## Trace Links", ""])
    for mode, row in modes.items():
        lines.append(f"`{mode}`:")
        lines.append("")
        for trace in row["trace_paths"]:
            trace_path = Path(trace)
            try:
                relative = trace_path.relative_to(path.parent)
            except ValueError:
                relative = trace_path
            lines.append(
                f"- [{trace_path.parent.parent.name}/{trace_path.parent.name}]({relative.as_posix()})"
            )
        lines.append("")
    lines.extend(
        [
            "",
            "## Runtime Environment",
            "",
            "```json",
            json.dumps(summary["runtime_environment"], indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _smoke_row(sample_root, prefix_actions):
    crs = sample_root / "variants/000-v000/representations/crs.json"
    return {
        "sample_id": "sample-20329",
        "identity": ["zero2cad100k-train", "sample-20329", "000", "v000"],
        "images": [
            str(sample_root / f"modalities/images/view_{index:02d}.png")
            for index in range(8)
        ],
        "gt_crs": str(crs),
        "gt_step": str(
            sample_root / "variants/000-v000/geometry/native/current-execution.step"
        ),
        "gt_action_count": len(json.loads(crs.read_text())["sequence"]),
        "prefix_actions": prefix_actions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser(
        "smoke", help="one real-checkpoint 20329 request per process"
    )
    smoke.add_argument(
        "--mode", choices=("image_to_cad", "continue_from_state"), required=True
    )
    smoke.add_argument("--sample-root", type=Path, default=SAMPLE_20329)
    smoke.add_argument("--prefix-actions", type=int, default=2)
    benchmark = sub.add_parser(
        "benchmark", help="two entrypoints over the fixed eight-row E1 manifest"
    )
    benchmark.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    for target in (smoke, benchmark):
        target.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
        target.add_argument("--output-dir", type=Path, required=True)
        target.add_argument("--device", default="cuda:0")
        target.add_argument("--cad-python", type=Path, default=DEFAULT_CAD_PYTHON)
        target.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
        target.add_argument(
            "--max-actions", type=int, default=8 if target is smoke else 64
        )
        target.add_argument("--max-atoms-per-action", type=int, default=4096)
        target.add_argument("--max-qwen-tokens", type=int, default=8192)
        target.add_argument("--qwen-cache", choices=("off", "action"), default="off")
        target.add_argument(
            "--grammar-runtime", choices=("reference", "cached"), default="reference"
        )
        target.add_argument(
            "--diagnose-sketch",
            action="store_true",
            help="record legal sketch Curve-list/type logits (requires <=512 atoms/action)",
        )
        target.add_argument("--sample-timeout-seconds", type=float, default=1800.0)
    args = parser.parse_args()
    if (
        min(args.max_actions, args.max_atoms_per_action, args.max_qwen_tokens) < 1
        or not math.isfinite(args.sample_timeout_seconds)
        or args.sample_timeout_seconds <= 0
    ):
        parser.error("generation limits and sample timeout must be positive and finite")
    if args.diagnose_sketch and args.max_atoms_per_action > 512:
        parser.error("sketch diagnostics require --max-atoms-per-action <=512")
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        parser.error(
            f"output directory already exists; choose a fresh path: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "results.jsonl").touch(exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    runtime = {
        **_gpu_metadata(device),
        "python_version": sys.version,
        "checkpoint": str(args.checkpoint),
        "qwen_model": str(MODEL),
        "qwen_cache": args.qwen_cache,
        "grammar_runtime": args.grammar_runtime,
        "checkpoint_load_mode": "single load for this process",
    }
    results_path = args.output_dir / "results.jsonl"
    records = []
    geometry_records = []
    error = None
    try:
        model, labels, processor, checkpoint_step, load_times = _load(
            args.checkpoint, device
        )
        runtime.update(load_times)
        runtime["checkpoint_global_step"] = checkpoint_step
        runtime["cold_end_to_end_clock_origin"] = "benchmark process monotonic start"
        if args.command == "smoke":
            row = _smoke_row(args.sample_root.resolve(), args.prefix_actions)
            rows = [row]
            modes = [args.mode]
            image_paths = [Path(item) for item in row["images"]]
            materialization_seconds = 0.0
            fallback_rows = []
        else:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            rows = manifest["records"]
            modes = ["image_to_cad", "continue_from_state"]
            providers = {}
            fallback_rows = _fallback_rows(manifest)
            used_fallbacks = set()
            replacements = []
            resolved_manifest = []
        first_result = True
        with results_path.open("a", encoding="utf-8") as stream:
            for row in rows:
                if args.command == "benchmark":
                    (
                        effective_row,
                        image_paths,
                        materialization_seconds,
                        input_events,
                    ) = _prepare_benchmark_row(
                        row,
                        fallback_rows,
                        used_fallbacks,
                        {item["sample_id"] for item in rows},
                        providers,
                        args.output_dir,
                    )
                    replacements.extend(
                        event
                        for event in input_events
                        if "replacement_sample_id" in event
                    )
                    if input_events:
                        with (args.output_dir / "asset-replacements.jsonl").open(
                            "a", encoding="utf-8"
                        ) as replacement_stream:
                            for event in input_events:
                                _json_line(replacement_stream, event)
                    if effective_row is None:
                        for mode in modes:
                            record = _asset_failure_record(
                                row,
                                mode,
                                args.checkpoint,
                                checkpoint_step,
                                "selected assets unavailable; no bounded E1 substitute available",
                            )
                            records.append(record)
                            _json_line(stream, record)
                        continue
                    if effective_row is not row:
                        resolved_manifest.append(
                            {
                                "slot_sample_id": row["sample_id"],
                                "sample_id": effective_row["sample_id"],
                                "identity": effective_row["identity"],
                                "gt_action_count": effective_row["gt_action_count"],
                                "prefix_actions": effective_row["prefix_actions"],
                                "replacement_for": row["sample_id"],
                            }
                        )
                    else:
                        resolved_manifest.append(
                            {
                                "slot_sample_id": row["sample_id"],
                                "sample_id": row["sample_id"],
                                "identity": row["identity"],
                                "gt_action_count": row["gt_action_count"],
                                "prefix_actions": row["prefix_actions"],
                            }
                        )
                    row = effective_row
                for mode in modes:
                    output = args.output_dir / "samples" / row["sample_id"] / mode
                    output.mkdir(parents=True, exist_ok=False)
                    request_started = time.perf_counter()
                    record = _run_request(
                        mode=mode,
                        row=row,
                        images=image_paths,
                        output=output,
                        model=model,
                        processor=processor,
                        labels=labels,
                        args=args,
                        device=device,
                        checkpoint_step=checkpoint_step,
                        materialization_seconds=materialization_seconds,
                        first_result=first_result,
                    )
                    if first_result:
                        record["cold_end_to_end_seconds"] = (
                            time.perf_counter() - SCRIPT_STARTED
                        )
                        first_result = False
                    if row.get("replacement_for"):
                        record["replacement_for_sample_id"] = row["replacement_for"]
                    record["runner_request_started_monotonic_offset_seconds"] = (
                        request_started - SCRIPT_STARTED
                    )
                    records.append(record)
                    _json_line(stream, record)
                    print(
                        json.dumps(
                            {
                                "sample_id": row["sample_id"],
                                "mode": mode,
                                "complete": record["complete_success"],
                                "new_commits": record["committed_new_actions"],
                                "warm_seconds": record["warm_generation_seconds"],
                                "failure": record["failure_stage"]
                                + "/"
                                + record["failure_code"]
                                if record["failure_stage"]
                                else None,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
        if args.command == "benchmark":
            runtime["asset_replacements"] = replacements
            (args.output_dir / "resolved-manifest.json").write_text(
                json.dumps(
                    {
                        "source_manifest": str(args.manifest.resolve()),
                        "checkpoint": str(args.checkpoint),
                        "max_actions": args.max_actions,
                        "records": resolved_manifest,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        runtime["results_path"] = str(results_path)
        if records:
            evaluator = ROOT / "scripts/evaluate_pointer_v06_freegen.py"
            geometry_path = args.output_dir / "geometry-results.jsonl"
            process = subprocess.run(
                [
                    str(args.cad_python),
                    str(evaluator),
                    "--results",
                    str(results_path),
                    "--output",
                    str(geometry_path),
                ],
                text=True,
                capture_output=True,
            )
            runtime["geometry_evaluation_exit_code"] = process.returncode
            if process.stdout:
                (args.output_dir / "geometry-evaluation.stdout.log").write_text(
                    process.stdout, encoding="utf-8"
                )
            if process.stderr:
                (args.output_dir / "geometry-evaluation.stderr.log").write_text(
                    process.stderr, encoding="utf-8"
                )
            if geometry_path.is_file():
                geometry_records = [
                    json.loads(line)
                    for line in geometry_path.read_text().splitlines()
                    if line
                ]
            geometry_by_key = {
                (row["sample_id"], row["mode"]): row for row in geometry_records
            }
            for record in records:
                geometry = geometry_by_key.get((record["sample_id"], record["mode"]))
                record["step_geometry_valid"] = (
                    geometry.get("generated_step_valid")
                    if geometry is not None
                    else None
                )
                record["geometry_failure"] = (
                    geometry.get("geometry_failure")
                    if geometry is not None
                    else "geometry_evaluator_result_missing"
                )
                if (
                    record["complete_success"]
                    and record["step_geometry_valid"] is not True
                ):
                    record["complete_success"] = False
                    record["termination_reason"] = "invalid_or_unverified_step"
                    record["failure_stage"] = (
                        "export" if geometry is not None else "geometry_evaluator"
                    )
                    record["failure_code"] = (
                        "step_validation" if geometry is not None else "result_missing"
                    )
                if (
                    record["valid_partial"]
                    and record["step_geometry_valid"] is not True
                ):
                    record["valid_partial"] = False
                if "smoke_checks" in record:
                    record["smoke_checks"]["crs_step_checks_passed"] = bool(
                        record["complete_success"] or record["valid_partial"]
                    )
                    record["smoke_generation_success"] = bool(
                        record["smoke_checks"]["qwen_forward_succeeded"]
                        and record["smoke_checks"]["at_least_one_new_action_committed"]
                        and record["smoke_checks"]["crs_step_checks_passed"]
                    )
            with results_path.open("w", encoding="utf-8") as stream:
                for record in records:
                    _json_line(stream, record)
        summary = _result_summary(records, geometry_records, runtime)
        if args.command == "smoke":
            smoke_record = records[0]
            smoke_record["smoke_generation_success"] = bool(
                smoke_record.get("smoke_checks", {}).get("qwen_forward_succeeded")
                and smoke_record.get("smoke_checks", {}).get(
                    "at_least_one_new_action_committed"
                )
                and smoke_record.get("smoke_checks", {}).get("crs_step_checks_passed")
            )
            runtime["smoke_generation_success"] = smoke_record[
                "smoke_generation_success"
            ]
            (args.output_dir / "results.jsonl").write_text(
                json.dumps(smoke_record, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            records = [smoke_record]
            summary = _result_summary(records, geometry_records, runtime)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _write_report(args.output_dir / "report.md", summary)
        if args.command == "smoke" and not runtime["smoke_generation_success"]:
            raise SystemExit(2)
    except Exception as exc:
        error = (
            exc.as_dict()
            if isinstance(exc, GenerationFailure)
            else {"stage": "runner", "code": type(exc).__name__, "message": str(exc)}
        )
        error.update(
            {
                "traceback": traceback.format_exc(limit=20),
                "cold_end_to_end_until_failure_seconds": time.perf_counter()
                - SCRIPT_STARTED,
                "runtime_environment": runtime,
            }
        )
        (args.output_dir / "run-error.json").write_text(
            json.dumps(error, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        raise
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
