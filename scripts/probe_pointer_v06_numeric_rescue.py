#!/usr/bin/env python3
"""Causal numeric-prefix rescue probe for sample-20329's first Sketch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_pointer_v06_prefix_divergence import (  # noqa: E402
    DEFAULT_GT_PROBE,
    DEFAULT_MANIFEST,
    DEFAULT_TRACES,
    inspect_inputs,
    run_branch,
    write_json,
)

DEFAULT_BASELINE = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/"
    "trace-after-curve-3.json"
)
DEFAULT_OUTPUT = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-rescue-20329-20261024"
)


class NumericRescue:
    """Allow only aligned numeric slots to replace the text entering Qwen."""

    def __init__(
        self,
        mode: str,
        gt_atoms: list[str],
        descriptors: list[dict],
        seed_position: int,
    ):
        if mode not in {"all_aligned_scalars", "first_scalar_only"}:
            raise ValueError(f"unsupported rescue mode: {mode}")
        self.mode = mode
        self.gt_atoms = gt_atoms
        self.descriptors = descriptors
        self.seed_position = seed_position
        self.generated: list[str] = []
        self.alignment_active = True
        self.first_scalar_done = False
        self.alignment_disabled_at = None
        self.interventions: list[dict] = []

    def _aligned_before(self, position: int) -> bool:
        expected = self.seed_position + len(self.generated)
        return (
            self.alignment_active
            and position == expected
            and position <= len(self.gt_atoms)
        )

    def numeric_slot(self, position: int, kind: str, predicted: str):
        if not self._aligned_before(position):
            return None
        if position >= len(self.gt_atoms):
            return None
        descriptor = self.descriptors[position]
        if (
            descriptor.get("category") != "numeric"
            or descriptor.get("numeric_kind") != kind
        ):
            self._disable_alignment(position, predicted, "numeric_slot_role_mismatch")
            return None
        if self.mode == "first_scalar_only" and self.first_scalar_done:
            return None
        replace = self.mode == "all_aligned_scalars" or not self.first_scalar_done
        if self.mode == "first_scalar_only" and not self.first_scalar_done:
            self.first_scalar_done = True
        return {
            "replacement": self.gt_atoms[position] if replace else predicted,
            "replace_even_if_equal": replace,
            "replacement_requested": replace,
            "slot_position": position,
            "slot_role": descriptor.get("component")
            or descriptor.get("role")
            or descriptor.get("field"),
            "json_path": descriptor.get("json_path"),
            "gt_value": self.gt_atoms[position],
            "model_value_before_write": predicted,
        }

    def record_numeric_write(self, record):
        if record is not None:
            self.interventions.append(dict(record))

    def _disable_alignment(self, position: int, atom: str, reason: str):
        self.alignment_active = False
        if self.alignment_disabled_at is None:
            descriptor = (
                self.descriptors[position] if position < len(self.descriptors) else {}
            )
            self.alignment_disabled_at = {
                "atom_index_zero_based": position,
                "reason": reason,
                "category": descriptor.get("category"),
                "gt": self.gt_atoms[position]
                if position < len(self.gt_atoms)
                else None,
                "written": atom,
            }

    def observe_generated_atom(
        self, position: int, category: str, atom: str, kind: str | None
    ):
        expected = self.seed_position + len(self.generated)
        if self.alignment_active:
            if position != expected or expected >= len(self.gt_atoms):
                self._disable_alignment(expected, atom, "atom_position_mismatch")
            else:
                descriptor = self.descriptors[expected]
                if category == "numeric":
                    aligned = (
                        descriptor.get("category") == "numeric"
                        and descriptor.get("numeric_kind") == kind
                    )
                    if not aligned:
                        self._disable_alignment(
                            expected, atom, "numeric_slot_role_mismatch"
                        )
                elif category in {"grammar", "deterministic_id"}:
                    aligned = descriptor.get("category") in {
                        "grammar",
                        "deterministic_id",
                    }
                    if not aligned or atom != self.gt_atoms[expected]:
                        self._disable_alignment(
                            expected, atom, "discrete_structure_divergence"
                        )
                else:
                    self._disable_alignment(expected, atom, "non_aligned_decision_type")
        self.generated.append(atom)

    def as_dict(self):
        return {
            "mode": self.mode,
            "seed_prefix_atoms": self.seed_position,
            "numeric_slot_count": len(self.interventions),
            "numeric_replacement_count": sum(
                bool(row.get("replacement_requested")) for row in self.interventions
            ),
            "changed_prediction_count": sum(
                bool(row.get("value_changed")) for row in self.interventions
            ),
            "first_scalar_done": self.first_scalar_done,
            "alignment_active_at_end": self.alignment_active,
            "alignment_disabled_at": self.alignment_disabled_at,
            "numeric_slots": self.interventions,
        }


def terminal_decision(trace: dict) -> dict | None:
    rows = [
        row
        for row in trace.get("curve_list_decisions", [])
        if row.get("after_curve") == 4
    ]
    if not rows:
        return None
    row = rows[0]
    exits = [item for item in row["legal_logits"] if item["atom"] != "<sx>"]
    exit_row = next((item for item in exits if item["atom"] == "<es>"), None)
    return {
        "prediction": row["prediction"],
        "margin": row["margin"],
        "es_legal": exit_row is not None,
        "es_logit": exit_row["logit"] if exit_row else None,
        "es_rank": exit_row["rank"] if exit_row else None,
        "legal_atoms": [item["atom"] for item in row["legal_logits"]],
        "action_atom_position": row["action_atom_position"],
        "same_gt_loop": row.get("same_gt_loop"),
        "gt_atom_at_decision": row.get("gt_atom_at_decision"),
        "numeric_alignment_active_before": row.get("numeric_alignment_active_before"),
        "semantically_comparable_to_gt_exit": (
            row.get("gt_atom_at_decision") == "<es>"
            and row.get("numeric_alignment_active_before") is True
            and row.get("same_gt_loop") is not False
            if "numeric_alignment_active_before" in row
            else None
        ),
    }


def baseline_result(path: Path, plan: dict, collator) -> tuple[dict, dict]:
    trace = json.loads(path.read_text(encoding="utf-8"))
    if (
        trace.get("seed", {}).get("after_curve") != 3
        or trace.get("seed", {}).get("prefix_atoms") != 53
        or trace.get("qwen_cache") != "off"
        or trace.get("decoder_numerics") != "bf16-flash_attention_2"
    ):
        raise ValueError(f"baseline trace is not the 53-Atom seed: {path}")
    numeric_slots = []
    position = 53
    for atom in trace.get("generated_atoms", []):
        if position >= len(plan["gt_action_atoms"]):
            break
        descriptor = plan["gt_descriptors"][position]
        if descriptor.get("category") == "numeric":
            ids = collator._encode_atom(atom)
            numeric_slots.append(
                {
                    "slot_position": position,
                    "slot_role": descriptor.get("component")
                    or descriptor.get("role")
                    or descriptor.get("field"),
                    "json_path": descriptor.get("json_path"),
                    "model_value": atom,
                    "gt_value": plan["gt_action_atoms"][position],
                    "written_value": atom,
                    "replacement_requested": False,
                    "replacement_applied": False,
                    "value_changed": atom != plan["gt_action_atoms"][position],
                    "model_subtoken_count": len(ids),
                    "written_subtoken_count": len(ids),
                    "written_context_subtoken_ids": ids,
                    "subtoken_source": "saved atom re-encoded with this run's tokenizer",
                }
            )
        elif atom != plan["gt_action_atoms"][position]:
            break
        position += 1
    terminal = terminal_decision(trace)
    if terminal is not None:
        terminal_position = terminal["action_atom_position"]
        terminal["gt_atom_at_decision"] = (
            plan["gt_action_atoms"][terminal_position]
            if terminal_position < len(plan["gt_action_atoms"])
            else None
        )
        aligned = True
        for offset, atom in enumerate(trace.get("generated_atoms", [])):
            position = 53 + offset
            if position >= terminal_position:
                break
            descriptor = plan["gt_descriptors"][position]
            if (
                descriptor.get("category") != "numeric"
                and atom != plan["gt_action_atoms"][position]
            ):
                aligned = False
                break
        terminal["numeric_alignment_active_before"] = aligned
        terminal["semantically_comparable_to_gt_exit"] = (
            aligned
            and terminal["same_gt_loop"] is not False
            and terminal["gt_atom_at_decision"] == "<es>"
        )
    result = {
        "mode": "baseline",
        "source_trace": str(path),
        "first_context_divergence_gt": trace.get("first_generated_vs_gt_divergence"),
        "first_model_prediction_divergence_gt": trace.get(
            "first_generated_vs_gt_divergence"
        ),
        "numeric_replacement_count": 0,
        "numeric_slots": numeric_slots,
        "numeric_interventions": [],
        "terminal_decision": terminal,
        "es_legal": bool(terminal and terminal["es_legal"]),
        "selected_es": bool(terminal and terminal["prediction"] == "<es>"),
        "closed_sketch": trace.get("closed_sketch", False),
        "committed": trace.get("committed", False),
        "generated_atoms": len(trace.get("generated_atoms", [])),
        "termination": trace.get("termination"),
        "wall_seconds": trace.get("wall_seconds"),
        "qwen_telemetry": trace.get("qwen_telemetry"),
    }
    return result, trace


def summarize_branch(mode: str, trace: dict) -> dict:
    terminal = terminal_decision(trace)
    result = {
        "mode": mode,
        "trace_file": trace.get("trace_file"),
        "first_context_divergence_gt": trace.get("first_context_divergence_gt"),
        "first_model_prediction_divergence_gt": trace.get(
            "first_model_prediction_divergence_gt"
        ),
        "numeric_replacement_count": trace.get("numeric_alignment", {}).get(
            "numeric_replacement_count", 0
        ),
        "numeric_slots": trace.get("numeric_alignment", {}).get("numeric_slots", []),
        "numeric_interventions": [
            slot
            for slot in trace.get("numeric_alignment", {}).get("numeric_slots", [])
            if slot.get("replacement_applied")
        ],
        "numeric_alignment": trace.get("numeric_alignment"),
        "terminal_decision": terminal,
        "es_legal": bool(terminal and terminal["es_legal"]),
        "selected_es": bool(terminal and terminal["prediction"] == "<es>"),
        "closed_sketch": trace.get("closed_sketch", False),
        "committed": trace.get("committed", False),
        "generated_atoms": len(trace.get("generated_atoms", [])),
        "termination": trace.get("termination"),
        "failure": trace.get("failure"),
        "wall_seconds": trace.get("wall_seconds"),
        "qwen_telemetry": trace.get("qwen_telemetry"),
    }
    return result


def load_saved_intervention_trace(path: Path, mode: str, seed: dict) -> dict:
    trace = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "seed.after_curve": (
            trace.get("seed", {}).get("after_curve"),
            seed["after_curve"],
        ),
        "seed.prefix_atoms": (
            trace.get("seed", {}).get("prefix_atoms"),
            seed["prefix_atoms"],
        ),
        "qwen_cache": (trace.get("qwen_cache"), "off"),
        "decoder_numerics": (trace.get("decoder_numerics"), "bf16-flash_attention_2"),
        "grammar_runtime": (trace.get("grammar_runtime"), "reference"),
        "numeric_intervention_mode": (trace.get("numeric_intervention_mode"), mode),
        "numeric_alignment.mode": (
            trace.get("numeric_alignment", {}).get("mode"),
            mode,
        ),
        "trace_file": (trace.get("trace_file"), path.name),
    }
    mismatches = [
        f"{key}: got {actual!r}, expected {wanted!r}"
        for key, (actual, wanted) in expected.items()
        if actual != wanted
    ]
    if trace.get("score_only") is not False:
        mismatches.append("trace is not a free-generation branch")
    if not trace.get("generated_atoms") or not trace.get("termination"):
        mismatches.append("trace has no completed generation record")
    if mismatches:
        raise ValueError(
            f"cannot reuse saved {mode} trace {path}: " + "; ".join(mismatches)
        )
    return trace


def report_markdown(summary: dict) -> str:
    lines = [
        "# sample-20329 Numerical Prefix Drift Rescue",
        "",
        "Final checkpoint `step-00010966`; first Sketch; GT prefix through Atom 53 "
        "(after Curve 3); BF16/FlashAttention 2; Qwen KV Cache OFF; greedy decoding.",
        "A is the saved 53-Atom baseline and was not rerun. B/C use the same live "
        "Worker and model predictor. Numeric replacements are applied before `_append_atom`, "
        "so the written Subtokens enter the next Qwen context.",
        "",
        "## A/B/C",
        "",
        "| Mode | First model divergence | First context divergence | Replacements | Curve-4 margin / top-1 | Same GT exit position? | `<es>` legal / selected | Closed / committed | Atoms / stop | Warm s |",
        "|---|---|---|---:|---:|---|---|---|---:|---:|",
    ]
    for row in summary["results"]:
        terminal = row.get("terminal_decision") or {}
        first = row.get("first_model_prediction_divergence_gt") or {}
        context = row.get("first_context_divergence_gt") or {}
        first_text = (
            f"{first.get('atom_index_zero_based')}/{first.get('type')}"
            if first
            else "none"
        )
        context_text = (
            f"{context.get('atom_index_zero_based')}/{context.get('type')}"
            if context
            else "none"
        )
        margin = terminal.get("margin")
        margin_text = (
            f"{margin:+.3f} / `{terminal.get('prediction')}`"
            if margin is not None
            else "none"
        )
        lines.append(
            f"| {row['mode']} | {first_text} | {context_text} | {row['numeric_replacement_count']} | "
            f"{margin_text} | {terminal.get('semantically_comparable_to_gt_exit')} | "
            f"{row['es_legal']} / {row['selected_es']} | "
            f"{row['closed_sketch']} / {row['committed']} | {row['generated_atoms']} / `{row['termination']}` | "
            f"{row['wall_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Aligned Numeric Slots",
            "",
            "Intervention branches log actual context token IDs; A's saved numeric strings are re-encoded with the same tokenizer.",
            "",
        ]
    )
    for row in summary["results"]:
        if not row.get("numeric_slots"):
            continue
        lines.append(f"### {row['mode']}")
        lines.extend(
            [
                "",
                "| Atom | Role | Model -> written (GT) | Applied | Model n | Written n | Written context Subtokens |",
                "|---:|---|---|---:|---:|---:|---|",
            ]
        )
        for item in row["numeric_slots"]:
            lines.append(
                f"| {item.get('slot_position')} | `{item.get('slot_role')}` | "
                f"`{item.get('model_value')}` -> `{item.get('written_value')}` (`{item.get('gt_value')}`) | "
                f"{item.get('replacement_applied')} | "
                f"{item.get('model_subtoken_count')} | {item.get('written_subtoken_count')} | "
                f"`{item.get('written_context_subtoken_ids')}` |"
            )
        if row["mode"] == "baseline":
            lines.append(
                "Saved baseline values were re-encoded from the trace; they were not captured as token IDs during that earlier run."
            )
        alignment = row.get("numeric_alignment") or {}
        if alignment.get("alignment_disabled_at"):
            lines.extend(
                [
                    "",
                    f"Replacement stopped at `{alignment['alignment_disabled_at']}` because the written prefix no longer matched GT.",
                ]
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "B tests all aligned numeric slots; C tests only the first aligned scalar at Atom 56. "
            "Neither branch forces a Grammar atom or an exit. A numeric value may differ while its structural "
            "slot remains aligned; the hook stops using GT values after the first discrete structure or slot-role mismatch. "
            "Compare Curve-4 margins as the same semantic GT exit only when the alignment column is true. "
            "A is a reference to the earlier short free-generation trace, "
            "not a new GPU run.",
            "",
            f"- Checkpoint: `{summary['checkpoint']}`",
            f"- Code commit: `{summary['code_commit']}`",
            f"- Output: `{summary['output_dir']}`",
            "- No geometry/IoU claim is made unless a branch produces a complete valid CAD output.",
            "",
        ]
    )
    for row in summary["results"]:
        if row.get("trace_file"):
            lines.append(f"- [{row['mode']} trace]({row['trace_file']})")
        elif row.get("source_trace"):
            lines.append(f"- [{row['mode']} saved trace]({row['source_trace']})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--trace", type=Path, action="append")
    parser.add_argument("--gt-probe", type=Path, default=DEFAULT_GT_PROBE)
    parser.add_argument("--baseline-trace", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=DEFAULT_BASELINE.parent / "summary.json",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--b3-source", type=Path)
    parser.add_argument("--cad-python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-atoms", type=int, default=48)
    parser.add_argument("--branch-timeout-seconds", type=int, default=90)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed B/C traces in an existing output directory and run only missing branches",
    )
    args = parser.parse_args()
    if args.max_new_atoms < 1 or args.branch_timeout_seconds < 1:
        parser.error("generation bounds must be positive")
    plan = inspect_inputs(args.manifest, args.trace or DEFAULT_TRACES, args.gt_probe)
    seed = next(item for item in plan["seeds"] if item["after_curve"] == 3)
    baseline_summary = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    if (
        baseline_summary.get("global_step") != 10966
        or baseline_summary.get("sample_id") != "sample-20329"
        or baseline_summary.get("numerics") != "bf16-flash_attention_2"
        or baseline_summary.get("qwen_cache") != "off"
        or Path(baseline_summary.get("checkpoint", "")).name != "step-00010966.pt"
    ):
        raise ValueError(
            "saved baseline does not match final-step BF16 FlashAttention, Cache-OFF settings"
        )
    baseline_trace = json.loads(args.baseline_trace.read_text(encoding="utf-8"))
    if baseline_trace.get("seed", {}).get("prefix_atoms") != 53:
        raise ValueError("saved baseline trace is not the same 53-Atom GT prefix")
    inspection_path = args.output_dir / "offline-inspection.json"
    final_paths = [
        args.output_dir / name
        for name in ("summary.json", "results.jsonl", "report.md")
    ]
    if args.resume:
        if not args.output_dir.is_dir():
            raise ValueError(
                f"--resume requires an existing output directory: {args.output_dir}"
            )
        existing_final = [str(path) for path in final_paths if path.exists()]
        if existing_final:
            raise ValueError(
                "refusing to overwrite completed output files: "
                + ", ".join(existing_final)
            )
        saved_traces = {
            "all_aligned_scalars": load_saved_intervention_trace(
                args.output_dir / "trace-B-all-aligned-scalars.json",
                "all_aligned_scalars",
                seed,
            ),
        }
        c_path = args.output_dir / "trace-C-first-scalar-only.json"
        if c_path.exists():
            saved_traces["first_scalar_only"] = load_saved_intervention_trace(
                c_path, "first_scalar_only", seed
            )
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        saved_traces = {}
    inspection = {
        "sample_id": plan["sample_id"],
        "seed": seed,
        "gt_cutpoints": plan["cutpoints"],
        "baseline_trace": str(args.baseline_trace),
        "intervention_contract": "numeric callback writes tokenizer output through predictor action_ids; alignment stops on the first discrete structure or numeric slot-role mismatch",
    }
    if inspection_path.exists():
        if (
            not args.resume
            or json.loads(inspection_path.read_text(encoding="utf-8")) != inspection
        ):
            raise ValueError(
                f"output inspection metadata already exists and does not match: {inspection_path}"
            )
    else:
        write_json(inspection_path, inspection)

    import torch
    from scripts.benchmark_pointer_v06_freegen import (
        DEFAULT_B3,
        DEFAULT_CAD_PYTHON,
        DEFAULT_CHECKPOINT,
        _gpu_metadata,
        _load,
    )
    from models.crs_pointercad.sequence import Stage2QwenCollator

    args.b3_source = args.b3_source or DEFAULT_B3
    args.cad_python = args.cad_python or DEFAULT_CAD_PYTHON
    args.checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("GPU probe needs a manually allocated ACP CUDA device")
    torch.cuda.set_device(device)
    model, labels, processor, step, load_times = _load(args.checkpoint, device)
    decoder = model.base_model.model
    if (
        next(decoder.parameters()).dtype != torch.bfloat16
        or decoder.config._attn_implementation != "flash_attention_2"
    ):
        raise ValueError(
            "numeric-rescue probe requires a BF16/FlashAttention checkpoint"
        )
    model.eval()
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary={atom: index for index, atom in enumerate(labels)}
    )
    baseline, _ = baseline_result(args.baseline_trace, plan, collator)

    results = [baseline]
    for mode, name in (
        ("all_aligned_scalars", "B-all-aligned-scalars"),
        ("first_scalar_only", "C-first-scalar-only"),
    ):
        if mode in saved_traces:
            branch = saved_traces[mode]
            results.append(summarize_branch(mode, branch))
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "reused": True,
                        "termination": branch["termination"],
                        "closed_sketch": branch["closed_sketch"],
                        "committed": branch["committed"],
                        "new_atoms": len(branch["generated_atoms"]),
                        "trace": str(args.output_dir / branch["trace_file"]),
                    }
                ),
                flush=True,
            )
            continue
        intervention = NumericRescue(
            mode, plan["gt_action_atoms"], plan["gt_descriptors"], seed["prefix_atoms"]
        )
        branch = run_branch(
            model,
            processor,
            labels,
            plan,
            seed,
            args,
            numeric_intervention=intervention,
        )
        branch["trace_file"] = f"trace-{name}.json"
        write_json(args.output_dir / branch["trace_file"], branch)
        results.append(summarize_branch(mode, branch))
        print(
            json.dumps(
                {
                    "mode": mode,
                    "termination": branch["termination"],
                    "closed_sketch": branch["closed_sketch"],
                    "committed": branch["committed"],
                    "new_atoms": len(branch["generated_atoms"]),
                    "trace": str(args.output_dir / branch["trace_file"]),
                }
            ),
            flush=True,
        )

    revision = subprocess.run(
        [
            "git",
            f"--git-dir=/mnt/afs/L202500475/outputs/model/legacy/worktree-artifacts/Pointer-CAD/.git/worktrees/Pointer-CAD-bplus-inference-p1-fixes-20261022",
            f"--work-tree={ROOT}",
            "rev-parse",
            "HEAD",
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    summary = {
        "schema": "pointer-v06-numeric-rescue-v1",
        "sample_id": "sample-20329",
        "seed": seed,
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "code_commit": revision,
        "numerics": "bf16-flash_attention_2",
        "qwen_cache": "off",
        "grammar_runtime": "reference",
        "max_new_atoms": args.max_new_atoms,
        "branch_timeout_seconds": args.branch_timeout_seconds,
        "resumed_partial_run": args.resume,
        "reused_branches": sorted(saved_traces),
        "gpu_environment": {**_gpu_metadata(device), **load_times},
        "output_dir": str(args.output_dir),
        "baseline_trace": str(args.baseline_trace),
        "results": results,
    }
    write_json(args.output_dir / "summary.json", summary)
    with (args.output_dir / "results.jsonl").open("x", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "report.md").write_text(
        report_markdown(summary), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(args.output_dir / "report.md"),
                "summary": str(args.output_dir / "summary.json"),
                "gpu_executed": True,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
