#!/usr/bin/env python3
"""Uncapped sample-20329 Sketch probe with short Scalar feedback formats."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_pointer_v06_prefix_divergence import (  # noqa: E402
    DEFAULT_GT_PROBE,
    DEFAULT_MANIFEST,
    DEFAULT_TRACES,
    inspect_inputs,
    run_branch,
    write_json as write_exclusive_json,
)

DEFAULT_REFERENCE = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-rescue-20329-20261024/summary.json"
)
DEFAULT_OUTPUT = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-approx-numeric-feedback-20329-20261024"
)
CURVE_ATOMS = {
    "<arc>",
    "<circle>",
    "<earc>",
    "<ellipse>",
    "<line>",
    "<nurbs>",
    "<polyline>",
}


def _feedback_rows(predictor_rows):
    rows = []
    for row in predictor_rows:
        feedback = (
            row.get("numeric_feedback") if row.get("category") == "numeric" else None
        )
        if feedback is None:
            continue
        rows.append(
            {
                "role": feedback.get("role"),
                "format": feedback.get("format"),
                "applied": feedback.get("applied"),
                "numeric_kind": feedback.get("numeric_kind"),
                "raw_value": feedback.get("model_value"),
                "written_value": feedback.get("written_value"),
                "raw_subtoken_count": feedback.get("model_subtoken_count"),
                "written_subtoken_count": feedback.get("written_subtoken_count"),
                "written_token_ids": feedback.get("written_context_subtoken_ids"),
                "written_tokens": feedback.get("written_context_subtokens"),
                "rounded_to_zero": feedback.get("rounded_to_zero", False),
            }
        )
    return rows


def _scalar_token_counts(rows):
    coordinates = [
        row
        for row in rows
        if (row.get("role") or "").startswith("sketch.local_curves[")
    ]
    return {
        "scalar_feedback_subtokens": sum(
            row.get("written_subtoken_count") or 0 for row in rows
        ),
        "coordinate_model_subtokens": sum(
            row.get("raw_subtoken_count") or 0 for row in coordinates
        ),
        "coordinate_context_subtokens": sum(
            row.get("written_subtoken_count") or 0 for row in coordinates
        ),
        "formatted_coordinate_slots": sum(
            bool(row.get("applied")) for row in coordinates
        ),
    }


def _gt_prefix_structure_matches(
    generated, gt_atoms, descriptors, gt_offset, decision_position
):
    for offset, atom in enumerate(generated):
        position = gt_offset + offset
        if position >= decision_position or position >= len(gt_atoms):
            break
        if descriptors[position].get("category") == "numeric":
            try:
                float(atom)
            except (TypeError, ValueError):
                return False
            continue
        if atom != gt_atoms[position]:
            return False
    return decision_position <= len(gt_atoms)


def _saved_raw_result(reference, seed, collator):
    baseline = next(
        (row for row in reference.get("results", []) if row.get("mode") == "baseline"),
        None,
    )
    if baseline is None:
        raise ValueError("reference summary is missing its saved raw-format baseline")
    trace_path = Path(baseline["source_trace"])
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if (
        trace.get("seed", {}).get("prefix_atoms") != seed["prefix_atoms"]
        or trace.get("seed", {}).get("after_curve") != seed["after_curve"]
        or trace.get("qwen_cache") != "off"
        or trace.get("decoder_numerics") != "bf16-flash_attention_2"
    ):
        raise ValueError(
            "saved raw trace does not match the requested GT prefix and inference numerics"
        )
    numeric_rows = []
    convert = getattr(collator.tokenizer, "convert_ids_to_tokens", None)
    for slot in baseline.get("numeric_slots", []):
        ids = slot.get("written_context_subtoken_ids", [])
        pieces = convert(ids) if convert is not None else None
        if isinstance(pieces, str):
            pieces = [pieces]
        numeric_rows.append(
            {
                "role": f"sketch.local_curves[3].{slot['slot_role']}",
                "format": "raw",
                "applied": False,
                "numeric_kind": "LENGTH",
                "raw_value": slot["model_value"],
                "written_value": slot["written_value"],
                "raw_subtoken_count": slot["model_subtoken_count"],
                "written_subtoken_count": slot["written_subtoken_count"],
                "written_token_ids": ids,
                "written_tokens": pieces,
                "rounded_to_zero": False,
            }
        )
    atoms = trace.get("generated_atoms", [])
    if len(atoms) != baseline.get("generated_atoms"):
        raise ValueError("saved raw trace Atom count differs from its result summary")
    generated_subtokens = sum(len(collator._encode_atom(atom)) for atom in atoms)
    counts = _scalar_token_counts(numeric_rows)
    terminal = baseline.get("terminal_decision") or {}
    return {
        "request": "gt_prefix_through_curve_3",
        "feedback_mode": "raw",
        "termination": baseline.get("termination"),
        "termination_class": "historical_48_atom_bound",
        "failure": trace.get("failure"),
        "autonomous_es": "<es>" in atoms,
        "commit_attempted": baseline.get("closed_sketch", False),
        "commit_success": baseline.get("committed", False),
        "generated_curve_count": sum(atom in CURVE_ATOMS for atom in atoms),
        "total_curve_count_in_sketch": seed["after_curve"]
        + sum(atom in CURVE_ATOMS for atom in atoms),
        "generated_atom_count": len(atoms),
        "generated_qwen_subtokens": generated_subtokens,
        **counts,
        "scalar_feedback": numeric_rows,
        "curve_4_decision": (
            {
                "prediction": terminal.get("prediction"),
                "continue_minus_best_exit_logit": terminal.get("margin"),
                "es_legal": terminal.get("es_legal"),
                "es_rank": terminal.get("es_rank"),
                "gt_atom_at_decision": terminal.get("gt_atom_at_decision"),
                "semantically_comparable_to_gt_exit": terminal.get(
                    "semantically_comparable_to_gt_exit"
                ),
            }
            if terminal
            else None
        ),
        "warm_seconds": baseline.get("wall_seconds"),
        "trace": str(trace_path),
        "qwen_telemetry": baseline.get("qwen_telemetry"),
    }


def _prefix_summary(trace, mode, seed, plan):
    feedback = _feedback_rows(
        [
            row
            for decision in trace.get("decisions", [])
            for row in decision.get("model_trace", [])
        ]
    )
    exit_row = next(
        (
            row
            for row in trace.get("curve_list_decisions", [])
            if row.get("after_curve") == 4
        ),
        None,
    )
    if exit_row is not None:
        position = exit_row["action_atom_position"]
        gt_atom = (
            plan["gt_action_atoms"][position]
            if position < len(plan["gt_action_atoms"])
            else None
        )
        structure_matches = _gt_prefix_structure_matches(
            trace.get("generated_atoms", [])[: exit_row["generated_atom_index"]],
            plan["gt_action_atoms"],
            plan["gt_descriptors"],
            seed["prefix_atoms"],
            position,
        )
        exit_row["gt_atom_at_decision"] = gt_atom
        exit_row["structurally_aligned_gt_prefix"] = structure_matches
        exit_row["semantically_comparable_to_gt_exit"] = bool(
            structure_matches and gt_atom is not None and gt_atom != "<sx>"
        )
    curves = sum(atom in CURVE_ATOMS for atom in trace.get("generated_atoms", []))
    failure = trace.get("failure")
    termination = trace.get("termination")
    if termination == "closed_and_committed":
        classification = "model_es_and_commit_success"
    elif termination == "timeout":
        classification = "time_censored"
    elif failure and failure.get("code") == "max_qwen_tokens":
        classification = "context_limit"
    elif failure:
        classification = "typed_failure"
    else:
        classification = termination or "unknown"
    counts = _scalar_token_counts(feedback)
    return {
        "request": "gt_prefix_through_curve_3",
        "feedback_mode": mode,
        "termination": termination,
        "termination_class": classification,
        "failure": failure,
        "autonomous_es": "<es>" in trace.get("generated_atoms", []),
        "commit_attempted": trace.get("commit_attempted", False),
        "commit_success": trace.get("committed", False),
        "generated_curve_count": curves,
        "total_curve_count_in_sketch": seed["after_curve"] + curves,
        "generated_atom_count": len(trace.get("generated_atoms", [])),
        "generated_qwen_subtokens": trace.get("generated_qwen_subtokens"),
        **counts,
        "scalar_feedback": feedback,
        "curve_4_decision": (
            {
                "prediction": exit_row["prediction"],
                "continue_minus_best_exit_logit": exit_row["margin"],
                "es_legal": any(
                    item["atom"] == "<es>" for item in exit_row["legal_logits"]
                ),
                "es_rank": next(
                    (
                        item["rank"]
                        for item in exit_row["legal_logits"]
                        if item["atom"] == "<es>"
                    ),
                    None,
                ),
                "gt_atom_at_decision": exit_row["gt_atom_at_decision"],
                "structurally_aligned_gt_prefix": exit_row[
                    "structurally_aligned_gt_prefix"
                ],
                "semantically_comparable_to_gt_exit": exit_row[
                    "semantically_comparable_to_gt_exit"
                ],
            }
            if exit_row
            else None
        ),
        "warm_seconds": trace.get("wall_seconds"),
        "trace": trace.get("trace_file"),
        "qwen_telemetry": trace.get("qwen_telemetry"),
    }


def _image_summary(trace_path, mode, wall_seconds, plan, fallback_failure=None):
    trace = (
        json.loads(trace_path.read_text(encoding="utf-8"))
        if trace_path.is_file()
        else {}
    )
    action = (trace.get("actions") or [{}])[0]
    atoms = action.get("atoms", [])
    predictor_rows = action.get("predictor_trace", [])
    feedback = _feedback_rows(predictor_rows)
    failure = trace.get("failure") or fallback_failure
    termination = trace.get("termination_reason")
    if failure and failure.get("stage") == "timeout":
        classification = "time_censored"
    elif failure and failure.get("code") == "max_qwen_tokens":
        classification = "context_limit"
    elif failure and failure.get("code") == "max_actions" and action.get("committed"):
        classification = "action_limit_after_commit"
    elif failure:
        classification = "typed_failure_or_action_budget"
    else:
        classification = termination or "unknown"
    curve4 = next(
        (
            row
            for row in predictor_rows
            if (row.get("sketch_diagnostic") or {}).get("site") == "curve_list"
            and row["sketch_diagnostic"].get("lines_so_far") == 4
        ),
        None,
    )
    diagnostic = curve4.get("sketch_diagnostic") if curve4 else None
    structurally_aligned = None
    gt_atom = None
    if curve4 is not None:
        position = diagnostic["action_atom_position"]
        gt_atom = (
            plan["gt_action_atoms"][position]
            if position < len(plan["gt_action_atoms"])
            else None
        )
        structurally_aligned = _gt_prefix_structure_matches(
            atoms[:position],
            plan["gt_action_atoms"],
            plan["gt_descriptors"],
            0,
            position,
        )
    timings = trace.get("timings", {})
    counts = _scalar_token_counts(feedback)
    return {
        "request": "image_to_cad_empty_state_first_action",
        "feedback_mode": mode,
        "termination": termination,
        "termination_class": classification,
        "failure": failure,
        "autonomous_es": "<es>" in atoms,
        "commit_attempted": action.get("commit_attempted", False),
        "commit_success": action.get("committed", False),
        "committed_feature_type": action.get("feature_type"),
        "generated_curve_count": sum(atom in CURVE_ATOMS for atom in atoms),
        "total_curve_count_in_sketch": sum(atom in CURVE_ATOMS for atom in atoms),
        "generated_atom_count": len(atoms),
        "generated_qwen_subtokens": timings.get("generated_qwen_subtokens"),
        **counts,
        "scalar_feedback": feedback,
        "curve_4_decision": (
            {
                "prediction": curve4.get("prediction"),
                "continue_minus_best_exit_logit": diagnostic.get(
                    "continue_minus_best_exit_logit"
                ),
                "es_legal": any(
                    item["atom"] == "<es>" for item in diagnostic["legal_logits"]
                ),
                "es_rank": next(
                    (
                        item["rank"]
                        for item in diagnostic["legal_logits"]
                        if item["atom"] == "<es>"
                    ),
                    None,
                ),
                "gt_atom_at_decision": gt_atom,
                "structurally_aligned_gt_prefix": structurally_aligned,
                "semantically_comparable_to_gt_exit": bool(
                    structurally_aligned and gt_atom is not None and gt_atom != "<sx>"
                ),
            }
            if diagnostic
            else None
        ),
        "warm_seconds": wall_seconds,
        "trace": str(trace_path) if trace_path.is_file() else None,
        "timings": timings,
    }


def _report(summary):
    lines = [
        "# B+ v0.6 Approximate Numeric Feedback",
        "",
        "sample-20329, final step-10966, BF16/FlashAttention 2, Cache OFF, greedy.",
        "GT prefix run starts after Curve 3 (53 Atoms). Feedback formatting applies only to Scalar Head LENGTH values in live Sketch Line endpoint slots; the same written value goes to the Qwen context and CAD Worker.",
        f"Qwen token limit {summary['max_qwen_tokens']} from model capacity {summary['model_context_capacity']}; per-Action Atom cap disabled; request deadline {summary['wall_timeout_seconds']}s.",
        "",
        "| Request | Mode | Auto es | Commit attempt/success | Curves | Atoms | Qwen subtokens | Scalar FB tokens | Coordinate raw/written | Curve-4 margin/top-1 | Warm s | Stop |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in summary["results"]:
        site = row.get("curve_4_decision") or {}
        margin = site.get("continue_minus_best_exit_logit")
        if margin is None:
            decision = "unobserved"
        elif site.get("semantically_comparable_to_gt_exit"):
            decision = f"matched {margin:+.3f}/{site.get('prediction')}"
        else:
            decision = f"unmatched {margin:+.3f}/{site.get('prediction')}"
        warm = row.get("warm_seconds")
        lines.append(
            f"| {row['request']} | {row['feedback_mode']} | {row['autonomous_es']} | "
            f"{row['commit_attempted']}/{row['commit_success']} | "
            f"{row['total_curve_count_in_sketch']} | {row['generated_atom_count']} | "
            f"{row.get('generated_qwen_subtokens')} | {row['scalar_feedback_subtokens']} | "
            f"{row['coordinate_model_subtokens']}/{row['coordinate_context_subtokens']} | "
            f"{decision} | {warm:.3f} | {row['termination_class']} |"
        )
    lines.extend(["", "## Scalar Feedback", ""])
    for row in summary["results"]:
        if not row["scalar_feedback"]:
            continue
        lines.extend(
            [
                f"### {row['request']} / {row['feedback_mode']}",
                "",
                "| Role | Raw -> written | Raw tokens | Written tokens | Rounded nonzero to zero |",
                "|---|---|---:|---:|---|",
            ]
        )
        for item in row["scalar_feedback"]:
            lines.append(
                f"| {item['role']} | {item['raw_value']} -> {item['written_value']} | "
                f"{item['raw_subtoken_count']} | {item['written_subtoken_count']} | "
                f"{item['rounded_to_zero']} |"
            )
    lines.extend(
        [
            "",
            "Timeouts are time-censored. A committed Sketch is not a complete CAD program or a geometry-quality result.",
            f"Checkpoint: {summary['checkpoint']} (step {summary['global_step']}).",
            f"Code commit: {summary['code_commit']}.",
            "",
        ]
    )
    for row in summary["results"]:
        if row.get("trace"):
            lines.append(
                f"- [{row['request']} / {row['feedback_mode']} trace]({row['trace']})"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--trace", type=Path, action="append")
    parser.add_argument("--gt-probe", type=Path, default=DEFAULT_GT_PROBE)
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--b3-source", type=Path)
    parser.add_argument("--cad-python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wall-timeout-seconds", type=float, default=900)
    parser.add_argument(
        "--max-qwen-tokens",
        type=int,
        help="defaults to the checkpoint max_position_embeddings",
    )
    args = parser.parse_args()
    if not math.isfinite(args.wall_timeout_seconds) or args.wall_timeout_seconds <= 0:
        parser.error("wall-timeout-seconds must be positive and finite")
    if args.max_qwen_tokens is not None and args.max_qwen_tokens < 1:
        parser.error("max-qwen-tokens must be positive")

    from scripts.benchmark_pointer_v06_freegen import (
        DEFAULT_B3,
        DEFAULT_CAD_PYTHON,
        DEFAULT_CHECKPOINT,
        _gpu_metadata,
        _load,
        _sample_alarm,
    )
    from models.crs_pointercad.inference_v06 import (
        GenerationTimeout,
        InferenceTelemetry,
        ModelPredictorV06,
        image_to_cad,
    )
    from models.crs_pointercad.sequence import Stage2QwenCollator
    import torch

    args.b3_source = args.b3_source or DEFAULT_B3
    args.cad_python = args.cad_python or DEFAULT_CAD_PYTHON
    args.checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    args.max_new_atoms = 0
    args.branch_timeout_seconds = args.wall_timeout_seconds
    plan = inspect_inputs(args.manifest, args.trace or DEFAULT_TRACES, args.gt_probe)
    seed = next(row for row in plan["seeds"] if row["after_curve"] == 3)
    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))
    if (
        reference.get("global_step") != 10966
        or reference.get("sample_id") != "sample-20329"
        or reference.get("numerics") != "bf16-flash_attention_2"
        or reference.get("qwen_cache") != "off"
    ):
        raise ValueError(
            "reference does not match sample-20329 step-10966 BF16 FlashAttention/Cache-OFF"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite nonempty output directory: {args.output_dir}"
        )
    write_exclusive_json(
        args.output_dir / "offline-inspection.json",
        {
            "sample_id": plan["sample_id"],
            "seed": seed,
            "images": plan["images"],
            "checkpoint": str(args.checkpoint),
            "reference_summary": str(args.reference_summary),
            "per_action_atom_limit": 0,
            "wall_timeout_seconds": args.wall_timeout_seconds,
        },
    )

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("probe requires a manually allocated ACP CUDA device")
    torch.cuda.set_device(device)
    model, labels, processor, step, load_times = _load(args.checkpoint, device)
    decoder = model.base_model.model
    if (
        next(decoder.parameters()).dtype != torch.bfloat16
        or decoder.config._attn_implementation != "flash_attention_2"
    ):
        raise ValueError(
            "numeric-feedback probe requires a BF16/FlashAttention checkpoint"
        )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary={atom: index for index, atom in enumerate(labels)}
    )
    model_context_capacity = int(decoder.config.max_position_embeddings)
    max_qwen_tokens = args.max_qwen_tokens or model_context_capacity
    if max_qwen_tokens > model_context_capacity:
        raise ValueError(
            "max-qwen-tokens exceeds the model's configured context capacity"
        )
    args.max_qwen_tokens = max_qwen_tokens
    model.eval()

    results = [_saved_raw_result(reference, seed, collator)]
    selected_mode = None
    for mode in ("sig6", "fixed3"):
        if mode == "fixed3" and results and results[-1]["commit_success"]:
            break
        args.numeric_feedback_format = mode
        started = time.perf_counter()
        trace = run_branch(model, processor, labels, plan, seed, args)
        trace["trace_file"] = f"trace-gt-prefix-{mode}.json"
        trace["numeric_feedback_format"] = mode
        result = _prefix_summary(trace, mode, seed, plan)
        write_exclusive_json(args.output_dir / trace["trace_file"], trace)
        results.append(result)
        print(
            json.dumps(
                {
                    "request": result["request"],
                    "mode": mode,
                    "termination": result["termination"],
                    "autonomous_es": result["autonomous_es"],
                    "commit_success": result["commit_success"],
                    "curves": result["total_curve_count_in_sketch"],
                    "atoms": result["generated_atom_count"],
                    "wall_seconds": time.perf_counter() - started,
                }
            ),
            flush=True,
        )
        if result["autonomous_es"] and result["commit_success"]:
            selected_mode = mode
            break

    if selected_mode is not None:
        image_dir = args.output_dir / f"image_to_cad-{selected_mode}"
        image_dir.mkdir()
        telemetry = InferenceTelemetry(device)
        predictor = ModelPredictorV06(
            model,
            processor,
            labels,
            max_qwen_tokens=max_qwen_tokens,
            telemetry=telemetry,
            use_cache=False,
            diagnose_sketch=True,
            numeric_feedback_format=selected_mode,
        )
        started = time.perf_counter()
        failure = None
        try:
            with _sample_alarm(args.wall_timeout_seconds):
                generated = image_to_cad(
                    plan["images"],
                    image_dir,
                    predictor=predictor,
                    cad_python=args.cad_python,
                    b3_source=args.b3_source,
                    max_actions=1,
                    max_atoms_per_action=0,
                    telemetry=telemetry,
                    grammar_runtime="reference",
                )
            failure = generated.failure
        except GenerationTimeout as exc:
            failure = exc.as_dict()
        result = _image_summary(
            image_dir / "generation-trace.json",
            selected_mode,
            time.perf_counter() - started,
            plan,
            failure,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "request": result["request"],
                    "mode": selected_mode,
                    "termination": result["termination"],
                    "autonomous_es": result["autonomous_es"],
                    "commit_success": result["commit_success"],
                    "curves": result["generated_curve_count"],
                    "atoms": result["generated_atom_count"],
                    "warm_seconds": result["warm_seconds"],
                    "trace": result["trace"],
                }
            ),
            flush=True,
        )

    git_dir = "/mnt/afs/L202500475/outputs/model/legacy/worktree-artifacts/Pointer-CAD/.git/worktrees/Pointer-CAD-bplus-inference-p1-fixes-20261022"
    revision = subprocess.run(
        ["git", f"--git-dir={git_dir}", f"--work-tree={ROOT}", "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    summary = {
        "schema": "pointer-v06-approx-numeric-feedback-v1",
        "sample_id": "sample-20329",
        "seed": seed,
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "code_commit": revision,
        "numerics": "bf16-flash_attention_2",
        "qwen_cache": "off",
        "grammar_runtime": "reference",
        "decoding": "greedy",
        "numeric_feedback_scope": "Scalar Head LENGTH values in local Sketch Line endpoint slots",
        "per_action_atom_limit": 0,
        "model_context_capacity": model_context_capacity,
        "max_qwen_tokens": max_qwen_tokens,
        "wall_timeout_seconds": args.wall_timeout_seconds,
        "gpu_environment": {**_gpu_metadata(device), **load_times},
        "reference_summary": str(args.reference_summary),
        "output_dir": str(args.output_dir),
        "selected_image_to_cad_mode": selected_mode,
        "results": results,
    }
    write_exclusive_json(args.output_dir / "summary.json", summary)
    with (args.output_dir / "results.jsonl").open("x", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "report.md").write_text(_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": str(args.output_dir / "summary.json"),
                "report": str(args.output_dir / "report.md"),
                "selected_image_to_cad_mode": selected_mode,
                "gpu_executed": True,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
