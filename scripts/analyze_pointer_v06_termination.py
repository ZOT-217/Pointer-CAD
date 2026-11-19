#!/usr/bin/env python3
"""Summarize supplied smoke directories only; no corpus/checkpoint access."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def analyze(run_dirs, output_dir, cache_parity=None):
    output_dir.mkdir(parents=True, exist_ok=False)
    rows, diagnostics, traces = [], [], []
    for directory in run_dirs:
        for line in (directory / "results.jsonl").read_text().splitlines():
            result = json.loads(line)
            trace = (
                json.loads(Path(result["trace_path"]).read_text())
                if result.get("trace_path")
                else {}
            )
            actions = trace.get("actions", [])
            atoms = [atom for action in actions for atom in action.get("atoms", [])]
            timing = result.get("timings", {})
            first = actions[0] if actions else {}
            row = {
                "run": directory.name,
                "sample_id": result["sample_id"],
                "mode": result["mode"],
                "checkpoint": result["checkpoint"],
                "global_step": result.get("global_step"),
                "qwen_cache": result.get("qwen_cache", "off"),
                "grammar_runtime": result.get("grammar_runtime", "reference"),
                "limits": {
                    key: result.get(key)
                    for key in (
                        "max_actions",
                        "max_atoms_per_action",
                        "max_qwen_tokens",
                        "sample_timeout_seconds",
                    )
                },
                "generated_atoms": len(atoms),
                "generated_lines": atoms.count("<line>"),
                "first_action_closed": "<es>" in first.get("atoms", []),
                "first_commit_attempted": first.get("commit_attempted", False),
                "first_action_committed": first.get("committed", False),
                "new_commits": result["committed_new_actions"],
                "prefix_actions": result.get("prefix_actions", 0),
                "valid_partial": result.get("valid_partial", False),
                "partial_is_prefix_only": (
                    bool(result.get("valid_partial"))
                    and result["committed_new_actions"] == 0
                ),
                "complete_success": result["complete_success"],
                "failure": result.get("failure"),
                "termination": result["termination_reason"],
                "qwen_forwards": timing.get("qwen_forward_count"),
                "qwen_computed_positions": timing.get("qwen_forward_input_tokens"),
                "qwen_context_positions": timing.get("qwen_forward_context_tokens"),
                "qwen_gpu_seconds": timing.get("qwen_forward_gpu_seconds"),
                "grammar_worker_seconds": timing.get(
                    "grammar_binding_worker_internal_seconds"
                ),
                "warm_seconds": result.get("warm_generation_seconds"),
                "gpu_peak_allocated_bytes": result.get("gpu_peak_allocated_bytes"),
                "gpu_peak_reserved_bytes": result.get("gpu_peak_reserved_bytes"),
                "worker_grammar_runtime": first.get("worker_grammar_runtime"),
                "trace": result.get("trace_path"),
            }
            for action in actions:
                for decision in action.get("predictor_trace", []):
                    diagnostic = decision.get("sketch_diagnostic")
                    if diagnostic:
                        diagnostics.append(
                            {
                                "run": directory.name,
                                "mode": result["mode"],
                                "action_index": action["index"],
                                "prediction": decision["prediction"],
                                **diagnostic,
                            }
                        )
            rows.append(row)
            traces.append(trace)
    comparisons = []
    for i, before in enumerate(rows):
        if before["qwen_cache"] != "off" or before["grammar_runtime"] != "reference":
            continue
        for j, after in enumerate(rows):
            if (
                after["qwen_cache"] != "action"
                or after["grammar_runtime"] != "cached"
                or any(
                    before[key] != after[key]
                    for key in ("sample_id", "mode", "checkpoint", "global_step")
                )
            ):
                continue
            compatible = before["limits"] == after["limits"] and all(
                traces[i].get(key) == traces[j].get(key)
                for key in ("images", "prefix_crs", "prefix_actions")
            )
            left = [
                atom
                for action in traces[i].get("actions", [])
                for atom in action.get("atoms", [])
            ]
            right = [
                atom
                for action in traces[j].get("actions", [])
                for atom in action.get("atoms", [])
            ]
            common = 0
            for a, b in zip(left, right):
                if a != b:
                    break
                common += 1
            comparisons.append(
                {
                    "before": before["run"],
                    "after": after["run"],
                    "mode": before["mode"],
                    "same_input_and_limits": compatible,
                    "atoms_exactly_equal": left == right,
                    "common_atom_prefix": common,
                    "first_atom_difference": None
                    if left == right
                    else {
                        "position": common,
                        "uncached": left[common] if common < len(left) else None,
                        "cached": right[common] if common < len(right) else None,
                    },
                    "warm_speed_ratio": before["warm_seconds"] / after["warm_seconds"]
                    if compatible and before["warm_seconds"] and after["warm_seconds"]
                    else None,
                }
            )
    parity = json.loads(cache_parity.read_text()) if cache_parity else None
    curve_summary = {}
    for row in rows:
        decisions = [
            item
            for item in diagnostics
            if item["run"] == row["run"] and item["site"] == "curve_list"
        ]
        if not decisions:
            continue
        margins = [
            item["continue_minus_best_exit_logit"]
            for item in decisions
            if item["continue_minus_best_exit_logit"] is not None
        ]
        es_ranks = [
            next(
                (
                    candidate["rank"]
                    for candidate in item["legal_logits"]
                    if candidate["atom"] == "<es>"
                ),
                None,
            )
            for item in decisions
        ]
        es_ranks = [rank for rank in es_ranks if rank is not None]
        curve_summary[row["run"]] = {
            "decision_count": len(decisions),
            "continue_predictions": sum(
                item["prediction"] == "<sx>" for item in decisions
            ),
            "es_legal_count": len(es_ranks),
            "es_rank_mean": statistics.fmean(es_ranks) if es_ranks else None,
            "continue_minus_best_exit_logit_mean": statistics.fmean(margins)
            if margins
            else None,
            "continue_minus_best_exit_logit_median": statistics.median(margins)
            if margins
            else None,
            "continue_minus_best_exit_logit_min": min(margins) if margins else None,
            "continue_minus_best_exit_logit_max": max(margins) if margins else None,
        }
    summary = {
        "actual_runs": rows,
        "comparisons": comparisons,
        "cache_parity": parity,
        "curve_decision_count": len(diagnostics),
        "curve_list_statistics": curve_summary,
        "measurement_note": "Only supplied run artifacts are used; unprovided measurements remain unavailable.",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (output_dir / "results.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    with (output_dir / "curve-decisions.jsonl").open("w") as stream:
        for row in diagnostics:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    lines = [
        "# B+ v0.6 termination and runtime",
        "",
        "All measurements below come from the supplied run artifacts; unprovided measurements remain unavailable. "
        "A continuation partial with zero new commits contains only the GT prefix and is not new generated geometry.",
        "",
        "| Run / mode | Atoms / Lines | GT Prefix Actions | First Action closed / committed | New commits | Valid partial | Termination |",
        "|---|---:|---:|---|---:|---|---|",
    ]
    for row in rows:
        failure = row["failure"] or {}
        code = (
            f"{failure.get('stage')}/{failure.get('code')}"
            if failure
            else row["termination"]
        )
        partial = (
            "prefix only"
            if row["partial_is_prefix_only"]
            else "yes"
            if row["valid_partial"]
            else "no"
        )
        lines.append(
            f"| {row['run']} / {row['mode']} | {row['generated_atoms']} / {row['generated_lines']} | "
            f"{row['prefix_actions']} | {row['first_action_closed']} / {row['first_action_committed']} | "
            f"{row['new_commits']} | {partial} | {code} |"
        )
    lines += [
        "",
        "| Run / mode | Qwen forwards / computed positions | Qwen GPU s | Grammar worker s | Grammar parses / probes | Warm s | Peak allocated / reserved GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def number(value):
        return f"{value:.3f}" if value is not None else "unmeasured"

    for row in rows:
        memory = [
            number(row[key] / 1024**3) if row[key] is not None else "unmeasured"
            for key in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes")
        ]
        grammar = row["worker_grammar_runtime"]
        parse_counts = (
            f"{grammar['status_parse_count']} / {grammar['candidate_probe_count']}"
            if grammar
            else "unavailable"
        )
        lines.append(
            f"| {row['run']} / {row['mode']} | {row['qwen_forwards']} / {row['qwen_computed_positions']} | "
            f"{number(row['qwen_gpu_seconds'])} | {number(row['grammar_worker_seconds'])} | {parse_counts} | "
            f"{number(row['warm_seconds'])} | {' / '.join(memory)} |"
        )
    if curve_summary:
        lines += [
            "",
            "## Curve-list Termination Decisions",
            "",
            "| Run | Decisions | `<sx>` predictions | `<es>` legal | Mean `<es>` rank | `<sx>` minus best exit logit, mean / median / min / max |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for run_name, stats in curve_summary.items():
            lines.append(
                f"| {run_name} | {stats['decision_count']} | {stats['continue_predictions']} | "
                f"{stats['es_legal_count']} | {number(stats['es_rank_mean'])} | "
                f"{number(stats['continue_minus_best_exit_logit_mean'])} / "
                f"{number(stats['continue_minus_best_exit_logit_median'])} / "
                f"{number(stats['continue_minus_best_exit_logit_min'])} / "
                f"{number(stats['continue_minus_best_exit_logit_max'])} |"
            )
    lines += [
        "",
        "GPU input positions count actual newly computed positions (uncached prefixes count repeatedly). "
        "Worker time is internal parsing/binding time. Parent, host and GPU timings overlap and must not be summed.",
        "",
        "Curve-list diagnostics are in `curve-decisions.jsonl`: each legal logit, rank, probability and "
        "the `<sx>` minus best exit margin. Existing traces without logits cannot supply these values.",
        "",
    ]
    for row in rows:
        lines.append(f"- [{row['run']} / {row['mode']}]({row['trace']})")
    for pair in comparisons:
        lines += [
            "",
            f"`{pair['mode']}`: same inputs/limits = {pair['same_input_and_limits']}; "
            f"exact atoms = {pair['atoms_exactly_equal']}; common prefix = {pair['common_atom_prefix']}; "
            f"warm time ratio = {number(pair['warm_speed_ratio'])}. "
            "Free-generation trajectory equality is separate from the fixed-prefix numerical cache parity check.",
        ]
    if parity:
        lines += [
            "",
            f"Fixed-prefix GPU parity (atol={parity['atol']}, rtol={parity['rtol']}): "
            f"inputs and cache positions audited = {parity.get('all_input_contracts_equal', 'not captured')}; "
            f"all outputs within tolerance = {parity['all_outputs_within_tolerance']}; "
            f"Grammar top1 = {parity['grammar_top1_agreement']}; Pointer-score tolerance = "
            f"{parity['pointer_scores_within_tolerance']}; Pointer top1 = {parity['pointer_top1_agreement']}. "
            "See summary.json for per-boundary differences. This prescribed-prefix test is not a generation success.",
        ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-parity", type=Path)
    args = parser.parse_args()
    summary = analyze(args.runs, args.output_dir, args.cache_parity)
    print(
        json.dumps(
            {
                "actual_runs": len(summary["actual_runs"]),
                "summary": str(args.output_dir / "summary.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
