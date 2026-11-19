#!/usr/bin/env python3
"""Real-checkpoint, physically prefix-truncated Sketch termination probe.

Uses the B4 v0.6 collator, action-local input contract, Native state loader,
and forward_ragged.  Future GT atoms are present in the host overlay only to
locate targets; they are sliced away before every model forward.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.training_v05 import action_inputs_v05
from scripts.benchmark_pointer_v06_freegen import (
    DEFAULT_CHECKPOINT,
    _gpu_metadata,
    _load,
    _sample_alarm,
)
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats

DEFAULT_MANIFEST = (
    ROOT / "benchmarks/pointer_v06_termination_learning_20261023/manifest.json"
)


def causal_decision_input(
    sequence, supervision, action_index, command_position, device
):
    """Mirror B4's shift, then physically remove the target and future atoms."""
    grammar = [
        (index, target)
        for index, target in enumerate(sequence.grammar_positions)
        if target.command_position == command_position
        and target.action_index == action_index
    ]
    if len(grammar) != 1:
        raise ValueError(
            f"Grammar target at command position {command_position} is not unique"
        )
    grammar_index, target = grammar[0]
    span = sequence.token_spans[command_position]
    if target.model_position != span.start - 1:
        raise ValueError(
            "B4 Grammar head/label shift differs from first-subtoken-minus-one contract"
        )
    action = next(
        a for a in sequence.action_boundaries if a.action_index == action_index
    )
    ids, mask, local = action_inputs_v05(sequence, action_index, device=device)
    site = local(target.model_position)
    prefix_length = site + 1
    if not sequence.conditioning_end <= prefix_length <= ids.shape[1]:
        raise ValueError("decision is outside the current causal action")
    if prefix_length != sequence.conditioning_end + span.start - action.start:
        raise ValueError("decision input accidentally includes the target subtoken")
    specs = []
    for pointer_index, pointer in enumerate(sequence.pointer_positions):
        if pointer.action_index != action_index:
            continue
        feedback = (
            sequence.feedback_positions[pointer_index]
            - action.start
            + sequence.conditioning_end
        )
        if feedback >= prefix_length:
            continue  # Scheduled feedback is not yet visible at this decision.
        source = supervision["pointer_targets"][pointer.source_index]
        specs.append(
            {
                "position": local(pointer.model_position),
                "feedback_position": feedback,
                "pointer_type": PointerType("PTR_" + source["kind"]),
                "target_index": source["target_index"],
            }
        )
    return ids[:, :prefix_length], mask[:, :prefix_length], specs, grammar_index


def score_decision(logits, labels, decision):
    scores = logits.detach().float().cpu().tolist()
    indices = {name: index for index, name in enumerate(labels)}
    legal = decision["legal_candidates"]
    if not legal or decision["gt_next_atom"] not in legal or "<sx>" not in legal:
        raise ValueError("manifest contains an invalid B3 legal set")
    ranked = sorted(legal, key=lambda atom: (-scores[indices[atom]], indices[atom]))
    ranks = {atom: rank for rank, atom in enumerate(ranked, 1)}
    gt = decision["gt_next_atom"]
    exits = decision["legal_exit_candidates"]
    best_exit = max(exits, key=lambda atom: scores[indices[atom]])
    return {
        "legal_logits": {atom: scores[indices[atom]] for atom in legal},
        "legal_ranks": ranks,
        "continue_logit": scores[indices["<sx>"]],
        "continue_legal_rank": ranks["<sx>"],
        "exit_logits": {atom: scores[indices[atom]] for atom in exits},
        "exit_legal_ranks": {atom: ranks[atom] for atom in exits},
        "continue_minus_exit": {
            atom: scores[indices["<sx>"]] - scores[indices[atom]] for atom in exits
        },
        "best_exit_atom": best_exit,
        "best_exit_logit": scores[indices[best_exit]],
        "continue_minus_best_exit": scores[indices["<sx>"]]
        - scores[indices[best_exit]],
        "gt_logit": scores[indices[gt]],
        "gt_legal_rank": ranked.index(gt) + 1,
        "best_exit_legal_rank": ranked.index(best_exit) + 1,
        "legal_top1": ranked[0],
        "top1_is_gt": ranked[0] == gt,
        "unmasked_top1": labels[
            max(range(len(scores)), key=lambda index: scores[index])
        ],
    }


def rate(rows):
    return {
        "correct": sum(row["top1_is_gt"] for row in rows),
        "total": len(rows),
        "accuracy": sum(row["top1_is_gt"] for row in rows) / len(rows)
        if rows
        else None,
    }


def distribution(values):
    return (
        {
            "count": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }
        if values
        else None
    )


def summarize(rows):
    result = {}
    for split in ("train_diagnostic", "fixed_e1"):
        group = [row for row in rows if row["split"] == split]
        ends = [row for row in group if row["decision_role"] == "gt_exit"]
        continues = [row for row in group if row["decision_role"] != "gt_exit"]
        by_curves = {}
        for count in sorted({row["curve_count"] for row in group}):
            bucket = [row for row in group if row["curve_count"] == count]
            by_curves[str(count)] = {
                "gt_exit": rate(
                    [row for row in bucket if row["decision_role"] == "gt_exit"]
                ),
                "gt_continue": rate(
                    [row for row in bucket if row["decision_role"] != "gt_exit"]
                ),
            }
        result[split] = {
            "samples": len({row["sample_id"] for row in group}),
            "sketch_actions": len(
                {(row["sample_id"], row["action_index"]) for row in group}
            ),
            "curve_lists": len(ends),
            "gt_exit": rate(ends),
            "gt_continue": rate(continues),
            "gt_exit_rank": distribution([row["gt_legal_rank"] for row in ends]),
            "continue_minus_best_exit_at_gt_exit": distribution(
                [row["continue_minus_best_exit"] for row in ends]
            ),
            "continue_minus_best_exit_at_gt_continue": distribution(
                [row["continue_minus_best_exit"] for row in continues]
            ),
            "by_curve_count": by_curves,
        }
    return result


def report_markdown(rows, summary, manifest_path, checkpoint, step):
    lines = [
        "# B+ v0.6 Sketch Termination Probe",
        "",
        f"Checkpoint: `{checkpoint}` (step {step}); manifest: `{manifest_path}`.",
        "Each forward receives only conditioning X, the current GT Native state, and the GT Action prefix",
        "strictly before the scored Atom. Earlier GT Pointer feedback is included only after its marker boundary.",
        "Legal candidates come from canonical B3 on the same GT prefix. All logits use checkpoint BF16/FlashAttention",
        "with Cache OFF; top-1 is computed over legal candidates.",
        "",
        "## Summary",
        "",
        "| Split | Samples | Curve lists | GT exit top-1 | GT continue top-1 | Exit continue-minus-best-exit median | Continue margin median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train_diagnostic", "fixed_e1"):
        item = summary[split]
        e, c = item["gt_exit"], item["gt_continue"]
        em = item["continue_minus_best_exit_at_gt_exit"]
        cm = item["continue_minus_best_exit_at_gt_continue"]
        lines.append(
            f"| {split} | {item['samples']} | {item['curve_lists']} | {e['correct']}/{e['total']} | "
            f"{c['correct']}/{c['total']} | {em['median']:.3f} | {cm['median']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## By Curve Count",
            "",
            "| Split | Curves in list | GT exit top-1 | GT continue top-1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for split in ("train_diagnostic", "fixed_e1"):
        for count, bucket in summary[split]["by_curve_count"].items():
            e, c = bucket["gt_exit"], bucket["gt_continue"]
            lines.append(
                f"| {split} | {count} | {e['correct']}/{e['total']} | {c['correct']}/{c['total']} |"
            )
    lines.extend(
        [
            "",
            "## Every GT Exit Point",
            "",
            "| Sample | Action | Loop | Curves | GT | GT logit | GT rank | Best exit | Best exit logit | `<sx>` logit | Margin | Legal top-1 | Correct |",
            "|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---|---|",
        ]
    )
    for row in rows:
        if row["decision_role"] != "gt_exit":
            continue
        loop = row["loop_path"].split(".loops[")[-1].split("]")[0]
        lines.append(
            f"| {row['sample_id']} | {row['action_index']} | {loop} | {row['curve_count']} | "
            f"`{row['gt_next_atom']}` | {row['gt_logit']:.3f} | {row['gt_legal_rank']} | "
            f"`{row['best_exit_atom']}` | {row['best_exit_logit']:.3f} | {row['continue_logit']:.3f} | "
            f"{row['continue_minus_best_exit']:.3f} | `{row['legal_top1']}` | {row['top1_is_gt']} |"
        )
    lines.extend(
        [
            "",
            "GT continue points, every legal candidate/logit/rank, causal prefix length, and per-point timings",
            "are in `termination-results.jsonl`. sample-20329 is excluded from the fixed E1 aggregate.",
            "",
        ]
    )
    return "\n".join(lines)


@torch.no_grad()
def run(args):
    manifest = json.loads(args.manifest.read_text())
    selection = load_v06_selection(manifest["selection"])
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError(
            "real-checkpoint termination probe requires an ACP CUDA device"
        )
    torch.cuda.set_device(device)
    model, labels, processor, step, load_times = _load(args.checkpoint, device)
    model.eval()
    grammar = {atom: index for index, atom in enumerate(labels)}
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    sources = {
        "train_diagnostic": {
            tuple(row["identity"]): row for row in selection["records"]
        },
        "fixed_e1": {
            tuple(row["identity"]): row for row in selection["validation_records"]
        },
    }
    subset = {split: [] for split in sources}
    for row in manifest["records"]:
        key, split = tuple(row["identity"]), row["split"]
        source = sources[split][key]
        if row["overlay"] != str(selection["_overlay_root"] / source["overlay"]):
            raise ValueError("manifest overlay differs from canonical selection")
        subset[split].append(source)
    corpora = {}
    for split in sources:
        selected = {
            **selection,
            "records": subset["train_diagnostic"],
            "validation_records": subset["fixed_e1"],
        }
        corpora[split] = CertifiedPointerV06Corpus(
            selected, split="train" if split == "train_diagnostic" else "validation"
        )
    rows = []
    started = time.perf_counter()
    try:
        with (args.output_dir / "termination-results.jsonl").open("x") as stream:
            for item in manifest["records"]:
                with _sample_alarm(args.sample_timeout_seconds):
                    corpus = corpora[item["split"]]
                    identity = tuple(item["identity"])
                    record = corpus.records[identity]
                    sequence = corpus.collate_record(identity, collator)
                    features = model.encode_visual(
                        sequence.pixel_values, sequence.image_grid_thw
                    )
                    by_action = defaultdict(list)
                    for decision in item["decisions"]:
                        by_action[decision["action_index"]].append(decision)
                    for action_index, decisions in sorted(by_action.items()):
                        state, brep = corpus.state_for(identity, action_index)
                        for decision in sorted(
                            decisions, key=lambda row: row["command_position"]
                        ):
                            ids, mask, specs, grammar_index = causal_decision_input(
                                sequence,
                                record.supervision,
                                action_index,
                                decision["command_position"],
                                device,
                            )
                            if (
                                sequence.grammar_targets[grammar_index].item()
                                != decision["gt_label_index"]
                            ):
                                raise ValueError(
                                    "manifest GT label differs from B4 collator at decision point"
                                )
                            torch.cuda.synchronize(device)
                            forward_started = time.perf_counter()
                            with uvnet_bn_batch_stats(model, True):
                                output = model.forward_ragged(
                                    input_ids=ids,
                                    attention_mask=mask,
                                    states=[state],
                                    pointer_specs=[specs],
                                    breps=[brep],
                                    pixel_values=sequence.pixel_values,
                                    image_grid_thw=sequence.image_grid_thw,
                                    context_positions=[sequence.context_position],
                                    visual_token_positions=[
                                        sequence.visual_token_positions
                                    ],
                                    visual_features=features,
                                )
                            torch.cuda.synchronize(device)
                            scored = score_decision(
                                output.grammar_logits[0, -1], labels, decision
                            )
                            row = {
                                **decision,
                                **scored,
                                "identity": list(identity),
                                "checkpoint": str(args.checkpoint),
                                "global_step": step,
                                "inference_numerics": "checkpoint_bf16_flash_attention_2",
                                "qwen_cache": "off",
                                "model_input_positions": ids.shape[1],
                                "gt_pointer_feedback_count": len(specs),
                                "forward_seconds": time.perf_counter()
                                - forward_started,
                            }
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                            stream.flush()
                            rows.append(row)
                            print(
                                json.dumps(
                                    {
                                        "sample_id": row["sample_id"],
                                        "action": action_index,
                                        "role": row["decision_role"],
                                        "gt": row["gt_next_atom"],
                                        "top1": row["legal_top1"],
                                        "gt_rank": row["gt_legal_rank"],
                                    }
                                ),
                                flush=True,
                            )
    finally:
        for corpus in corpora.values():
            corpus.close()
    result = {
        "schema": "pointer-v06-termination-probe-result-v1",
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "decisions": len(rows),
        "elapsed_after_load_seconds": time.perf_counter() - started,
        "runtime_environment": {**_gpu_metadata(device), **load_times},
        "teacher_forcing": "physical action-prefix truncation; no future GT model inputs",
        "summary": summarize(rows),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (args.output_dir / "report.md").write_text(
        report_markdown(rows, result["summary"], args.manifest, args.checkpoint, step)
    )
    print(
        json.dumps(
            {
                "report": str(args.output_dir / "report.md"),
                "decisions": len(rows),
                "summary": result["summary"],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-timeout-seconds", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except BaseException as exc:
        (args.output_dir / "error.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}, indent=2)
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
