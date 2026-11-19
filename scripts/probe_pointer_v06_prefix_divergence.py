#!/usr/bin/env python3
"""Single-sample GT-vs-free Sketch prefixes; GPU runs only when --inspect-only is absent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_pointer_v06_termination_probe import curve_lists, next_after_curve

DEFAULT_MANIFEST = (
    ROOT / "benchmarks/pointer_v06_termination_learning_20261023/manifest.json"
)
BASE_COMMIT = "9076cb7a0b9be4605f799450589b1ca8190ad573"
WORKTREE_GIT_DIR = Path(
    "/mnt/afs/L202500475/outputs/model/legacy/worktree-artifacts/Pointer-CAD/.git/worktrees/Pointer-CAD-bplus-inference-p1-fixes-20261022"
)
OUTPUTS = Path("/mnt/afs/L202500475/outputs")
DEFAULT_TRACES = (
    OUTPUTS
    / "pointer-v06-term-20329-baseline-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json",
    OUTPUTS
    / "pointer-v06-term-20329-optimized-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json",
)
DEFAULT_GT_PROBE = (
    OUTPUTS / "pointer-v06-termination-gt-prefix-20261023/termination-results.jsonl"
)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def first_difference(gt_atoms, predicted_atoms, descriptors, *, start=0):
    for offset, predicted in enumerate(predicted_atoms):
        position = start + offset
        if position >= len(gt_atoms):
            return {
                "atom_index_zero_based": position,
                "gt": None,
                "predicted": predicted,
                "type": "beyond_gt_action",
            }
        if gt_atoms[position] != predicted:
            descriptor = descriptors[position]
            return {
                "atom_index_zero_based": position,
                "atom_number_one_based": position + 1,
                "gt": gt_atoms[position],
                "predicted": predicted,
                "type": descriptor["category"],
                "field": descriptor.get("field"),
                "json_path": descriptor.get("json_path"),
            }
    return None


def inspect_inputs(manifest_path, trace_paths, gt_probe_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(
        row for row in manifest["records"] if row["sample_id"] == "sample-20329"
    )
    overlay = json.loads(Path(item["overlay"]).read_text(encoding="utf-8"))
    supervision = overlay["supervision"]
    command = supervision["command"]
    action = command["action_boundaries"][0]
    if (
        action["action_index"] != 0
        or action["start"] != 0
        or action["feature_id"] != "sketch_000001"
    ):
        raise ValueError("sample-20329's first action is not the expected Sketch")
    gt = command["tokens"][action["start"] : action["end"]]
    descriptors = command["emission_descriptors"][action["start"] : action["end"]]
    if any(slot["action_index"] == 0 for slot in command["pointer_slots"]):
        raise ValueError(
            "first Sketch unexpectedly needs a GT pointer to replay its prefix"
        )
    groups = [
        (path, rows)
        for (index, path), rows in curve_lists(supervision).items()
        if index == 0
    ]
    if len(groups) != 1 or len(groups[0][1]) != 4:
        raise ValueError("expected exactly one four-Curve list in the first Sketch")
    loop_path, curves = groups[0]
    cutpoints = [
        next_after_curve(supervision, start, path, action["end"])
        for start, _, path in curves
    ]
    if cutpoints != [33, 43, 53, 63] or [gt[pos] for pos in cutpoints] != [
        "<sx>"
    ] * 3 + ["<es>"]:
        raise ValueError(f"unexpected GT Curve decision positions: {cutpoints}")
    prior_gt = {}
    for line in gt_probe_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["sample_id"] == "sample-20329" and row["action_index"] == 0:
            prior_gt[row["action_prefix_atoms"]] = {
                "margin": row["continue_minus_best_exit"],
                "top1": row["legal_top1"],
                "gt": row["gt_next_atom"],
                "source": str(gt_probe_path),
            }
    prior_traces = []
    image_paths = None
    for path in trace_paths:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace["mode"] != "image_to_cad" or trace["prefix_action_count"] != 0:
            raise ValueError(f"expected empty-state image-to-CAD trace: {path}")
        if (
            len(trace["images"]) != 8
            or len(trace["actions"]) != 1
            or trace["actions"][0]["index"] != 0
        ):
            raise ValueError(f"trace is not the expected first Sketch: {path}")
        if image_paths is None:
            image_paths = trace["images"]
        elif image_paths != trace["images"]:
            raise ValueError("supplied free-run traces used different images")
        generated = trace["actions"][0]["atoms"]
        first = first_difference(gt, generated, descriptors)
        if first is None:
            raise ValueError(
                "saved long trace unexpectedly matches the whole first GT Sketch"
            )
        first_numeric = next(
            (
                first_difference(gt, [atom], descriptors, start=position)
                for position, atom in enumerate(generated[: len(gt)])
                if descriptors[position]["category"] == "numeric"
                and atom != gt[position]
            ),
            None,
        )
        free_margins = {}
        for decision in trace["actions"][0].get("predictor_trace", []):
            diagnostic = decision.get("sketch_diagnostic", {})
            if diagnostic.get("site") == "curve_list" and diagnostic.get(
                "lines_so_far"
            ) in (1, 2, 3, 4):
                count = diagnostic["lines_so_far"]
                free_margins.setdefault(
                    count,
                    {
                        "margin": diagnostic["continue_minus_best_exit_logit"],
                        "prediction": decision["prediction"],
                        "atom_position": diagnostic["action_atom_position"],
                    },
                )
        prior_traces.append(
            {
                "path": str(path),
                "first_divergence": first,
                "first_numeric_at_same_position_after_drift": first_numeric,
                "curve_list_margins_by_curve_count": free_margins,
                "generated_atom_count": len(generated),
                "failure": trace.get("failure"),
            }
        )
    return {
        "sample_id": "sample-20329",
        "base_commit": BASE_COMMIT,
        "overlay": str(item["overlay"]),
        "gt_probe": str(gt_probe_path),
        "gt_action_atoms": gt,
        "gt_descriptors": descriptors,
        "loop_path": loop_path,
        "cutpoints": cutpoints,
        "seeds": [
            {
                "after_curve": index + 1,
                "prefix_atoms": position,
                "gt_next": gt[position],
            }
            for index, position in enumerate(cutpoints[:3])
        ],
        "terminal_control": {
            "after_curve": 4,
            "prefix_atoms": cutpoints[3],
            "gt_next": "<es>",
        },
        "prior_gt_decisions": prior_gt,
        "prior_free_traces": prior_traces,
        "images": image_paths,
    }


def diagnostic_at(predictor, category, choice):
    if category != "grammar":
        return None
    for row in reversed(predictor.decisions):
        if row.get("category") == "grammar" and row.get("prediction") == choice:
            return row.get("sketch_diagnostic")
    return None


def run_branch(
    model,
    processor,
    labels,
    plan,
    seed,
    args,
    *,
    score_only=False,
    numeric_intervention=None,
    capture_prefix_numeric_positions=(),
):
    from models.crs_pointercad.inference_v06 import (
        CadWorkerClient,
        GenerationFailure,
        InferenceTelemetry,
        MARKER_TO_KIND,
        ModelPredictorV06,
        GenerationTimeout,
    )
    from scripts.benchmark_pointer_v06_freegen import _sample_alarm

    telemetry = InferenceTelemetry(next(model.parameters()).device)
    predictor = ModelPredictorV06(
        model,
        processor,
        labels,
        use_cache=False,
        diagnose_sketch=True,
        telemetry=telemetry,
        max_qwen_tokens=getattr(args, "max_qwen_tokens", 8192),
        numeric_feedback_format=getattr(args, "numeric_feedback_format", "raw"),
    )
    prefix = plan["gt_action_atoms"][: seed["prefix_atoms"]]
    trace = {
        "seed": seed,
        "gt_prefix_atoms": prefix,
        "score_only": score_only,
        "qwen_cache": "off",
        "decoder_numerics": "bf16-flash_attention_2",
        "grammar_runtime": "reference",
        "numeric_feedback_format": predictor.numeric_feedback_format,
        "max_new_atoms": args.max_new_atoms,
        "max_qwen_tokens": predictor.max_qwen_tokens,
        "generated_atoms": [],
        "model_predicted_atoms": [],
        "decisions": [],
        "curve_list_decisions": [],
        "first_generated_vs_gt_divergence": None,
        "closed_sketch": False,
        "commit_attempted": False,
        "committed": False,
        "failure": None,
        "termination": None,
    }
    captured_positions = set(capture_prefix_numeric_positions)
    if captured_positions:
        trace["prefix_numeric_subtokens"] = []
    if numeric_intervention is not None:
        trace["numeric_intervention_mode"] = numeric_intervention.mode
        trace["first_model_prediction_divergence_gt"] = None
        trace["first_context_divergence_gt"] = None
    started = time.perf_counter()
    curves_so_far = seed["after_curve"]
    same_gt_loop = True
    generated_start = 0
    seed_qwen_subtokens = 0
    try:
        with _sample_alarm(args.branch_timeout_seconds):
            with CadWorkerClient(
                cad_python=args.cad_python,
                b3_source=args.b3_source,
                grammar_runtime="reference",
                telemetry=telemetry,
            ) as worker:
                worker.request("init", prefix_crs=None, prefix_actions=None)
                predictor.prepare(plan["images"])
                opened = worker.request("begin_action")
                predictor.start_action(opened["snapshot"], opened["summary"])
                response = opened
                for position, atom in enumerate(prefix):
                    decision = response.get("decision")
                    if decision is None or decision["category"] == "pointer":
                        raise ValueError(
                            f"GT prefix has an unexpected Worker decision at {position}: {decision}"
                        )
                    if (
                        decision["category"] in {"grammar", "deterministic_id"}
                        and atom not in decision["choices"]
                    ):
                        raise ValueError(
                            f"GT prefix Atom {position} is not Worker-legal: {atom}"
                        )
                    prior_token_count = len(predictor.action_ids)
                    predictor._append_atom(atom)
                    if position in captured_positions:
                        trace["prefix_numeric_subtokens"].append(
                            {
                                "atom_position": position,
                                "atom": atom,
                                "token_ids": predictor.action_ids[prior_token_count:],
                            }
                        )
                    response = worker.request("advance", atom=atom)
                first_decision = response.get("decision")
                if (
                    first_decision is None
                    or first_decision["category"] != "grammar"
                    or "<sx>" not in first_decision["choices"]
                ):
                    raise ValueError(
                        f"seed does not end at a live Curve-list decision: {seed}"
                    )
                generated_start = len(predictor.action_ids)
                seed_qwen_subtokens = generated_start
                atom_limit = 1 if score_only else args.max_new_atoms
                while atom_limit == 0 or len(trace["generated_atoms"]) < atom_limit:
                    decision = response.get("decision")
                    if decision is None:
                        raise GenerationFailure(
                            "grammar",
                            "missing_decision",
                            "no decision before Sketch closure",
                        )
                    category = decision["category"]
                    atom_position = len(predictor.action_atoms)
                    alignment_active_before = (
                        numeric_intervention.alignment_active
                        if numeric_intervention is not None
                        else None
                    )
                    before = len(predictor.decisions)
                    if category == "grammar":
                        choices = tuple(
                            atom
                            for atom in decision["choices"]
                            if atom not in MARKER_TO_KIND
                            or opened["summary"]["candidate_counts"][
                                MARKER_TO_KIND[atom]
                            ]
                            > 0
                        )
                        atom = predictor.grammar_atom(choices)
                    elif category == "deterministic_id":
                        if len(decision["choices"]) != 1:
                            raise GenerationFailure(
                                "grammar",
                                "deterministic_id",
                                "ambiguous deterministic ID",
                            )
                        atom = decision["choices"][0]
                        predictor.deterministic_atom(atom)
                    elif category == "numeric":
                        atom = predictor.numeric_atom(
                            decision["numeric_kind"],
                            numeric_override=(
                                numeric_intervention.numeric_slot
                                if numeric_intervention is not None
                                else None
                            ),
                        )
                        if numeric_intervention is not None:
                            numeric_intervention.record_numeric_write(
                                predictor.last_numeric_intervention
                            )
                    elif category == "text":
                        atom = predictor.text_atom()
                    else:
                        raise GenerationFailure(
                            "grammar", "decision_type", f"unexpected {category}"
                        )
                    diagnostic = diagnostic_at(predictor, category, atom)
                    model_atom = atom
                    if category == "numeric":
                        model_atom = predictor.decisions[-1]["model_value"]
                    if numeric_intervention is not None:
                        numeric_intervention.observe_generated_atom(
                            atom_position, category, atom, decision.get("numeric_kind")
                        )
                    record = {
                        "category": category,
                        "atom": atom,
                        "model_value": model_atom,
                        "numeric_kind": decision.get("numeric_kind"),
                        "model_trace": predictor.decisions[before:],
                        "sketch_diagnostic": diagnostic,
                    }
                    trace["decisions"].append(record)
                    trace["generated_atoms"].append(atom)
                    trace["model_predicted_atoms"].append(model_atom)
                    if numeric_intervention is not None:
                        position = (
                            seed["prefix_atoms"] + len(trace["generated_atoms"]) - 1
                        )
                        if trace["first_model_prediction_divergence_gt"] is None:
                            trace["first_model_prediction_divergence_gt"] = (
                                first_difference(
                                    plan["gt_action_atoms"],
                                    [model_atom],
                                    plan["gt_descriptors"],
                                    start=position,
                                )
                            )
                        if trace["first_context_divergence_gt"] is None:
                            trace["first_context_divergence_gt"] = first_difference(
                                plan["gt_action_atoms"],
                                [atom],
                                plan["gt_descriptors"],
                                start=position,
                            )
                    if diagnostic and diagnostic["site"] == "curve_list":
                        trace["curve_list_decisions"].append(
                            {
                                "generated_atom_index": len(trace["generated_atoms"])
                                - 1,
                                "after_curve": curves_so_far,
                                "same_gt_loop": same_gt_loop,
                                "action_atom_position": diagnostic[
                                    "action_atom_position"
                                ],
                                "qwen_context_tokens": diagnostic.get(
                                    "qwen_context_tokens"
                                ),
                                "prediction": atom,
                                "margin": diagnostic["continue_minus_best_exit_logit"],
                                "legal_logits": diagnostic["legal_logits"],
                                **(
                                    {
                                        "numeric_alignment_active_before": alignment_active_before,
                                        "gt_atom_at_decision": plan["gt_action_atoms"][
                                            diagnostic["action_atom_position"]
                                        ]
                                        if diagnostic["action_atom_position"]
                                        < len(plan["gt_action_atoms"])
                                        else None,
                                    }
                                    if numeric_intervention is not None
                                    else {}
                                ),
                            }
                        )
                        if atom == "<sx>":
                            curves_so_far += 1
                        else:
                            same_gt_loop = False
                    if trace["first_generated_vs_gt_divergence"] is None:
                        trace["first_generated_vs_gt_divergence"] = first_difference(
                            plan["gt_action_atoms"],
                            [atom],
                            plan["gt_descriptors"],
                            start=seed["prefix_atoms"]
                            + len(trace["generated_atoms"])
                            - 1,
                        )
                    if score_only:
                        trace["termination"] = "score_only"
                        break
                    response = worker.request("advance", atom=atom)
                    pending = response.get("decision")
                    if pending is not None and pending["category"] == "pointer":
                        selected = predictor.pointer(pending["kind"], pending["role"])
                        bound = worker.request("bind", kind=pending["kind"], **selected)
                        forced_start = len(predictor.action_atoms)
                        predictor.forced_atoms(bound["forced_atoms"])
                        if numeric_intervention is not None:
                            for offset, forced_atom in enumerate(bound["forced_atoms"]):
                                numeric_intervention.observe_generated_atom(
                                    forced_start + offset,
                                    "candidate_binding_geometry",
                                    forced_atom,
                                    None,
                                )
                        trace["decisions"].append(
                            {
                                "category": "typed_pointer",
                                "kind": pending["kind"],
                                "role": pending["role"],
                                "candidate_index": selected["index"],
                                "candidate_key": selected["key"],
                                "forced_atoms": bound["forced_atoms"],
                            }
                        )
                        trace["generated_atoms"].extend(bound["forced_atoms"])
                        trace["model_predicted_atoms"].extend(bound["forced_atoms"])
                        response = bound
                    if (
                        atom == "<es>"
                        and "<result_bodies>" not in predictor.action_atoms
                    ) or atom == "<em>":
                        trace["closed_sketch"] = True
                        trace["commit_attempted"] = True
                        committed = worker.request("commit", final=atom == "<em>")
                        trace["committed"] = True
                        trace["committed_feature_type"] = committed["feature"]["type"]
                        trace["committed_feature"] = committed["feature"]
                        trace["termination"] = "closed_and_committed"
                        break
                else:
                    trace["termination"] = "max_new_atoms"
    except (GenerationFailure, GenerationTimeout) as exc:
        trace["failure"] = exc.as_dict()
        trace["termination"] = (
            "timeout" if isinstance(exc, GenerationTimeout) else "typed_failure"
        )
    trace["qwen_telemetry"] = telemetry.as_dict(
        synchronize_cuda=trace["termination"] != "timeout"
    )
    trace["wall_seconds"] = time.perf_counter() - started
    trace["generated_qwen_subtokens"] = max(
        0, len(predictor.action_ids) - generated_start
    )
    trace["gt_seed_qwen_subtokens"] = seed_qwen_subtokens
    if numeric_intervention is not None:
        trace["numeric_alignment"] = numeric_intervention.as_dict()
    return trace


def add_comparisons(plan, branches):
    anchors = {}
    for branch in branches:
        if branch["curve_list_decisions"]:
            site = branch["curve_list_decisions"][0]
            if not site["same_gt_loop"]:
                continue
            anchors[site["after_curve"]] = {
                "margin": site["margin"],
                "top1": site["prediction"],
                "source": "live_gt_prefix",
            }
    control = next((branch for branch in branches if branch["score_only"]), None)
    if control and control["curve_list_decisions"]:
        site = control["curve_list_decisions"][0]
        anchors[4] = {
            "margin": site["margin"],
            "top1": site["prediction"],
            "source": "live_gt_prefix_score_only",
        }
    rows = []
    for branch in branches:
        if branch["score_only"]:
            continue
        for site in branch["curve_list_decisions"]:
            if not site["same_gt_loop"]:
                continue
            count = site["after_curve"]
            if count in anchors:
                rows.append(
                    {
                        "seed_after_curve": branch["seed"]["after_curve"],
                        "branch_after_curve": count,
                        "matched_on": "loop_and_curve_count",
                        "prefix_identical": site["generated_atom_index"] == 0,
                        "gt_live_margin": anchors[count]["margin"],
                        "branch_margin": site["margin"],
                        "branch_minus_gt_margin": site["margin"]
                        - anchors[count]["margin"],
                        "gt_live_top1": anchors[count]["top1"],
                        "branch_top1": site["prediction"],
                    }
                )
    return anchors, rows


def report_markdown(plan, summary=None):
    first = plan["prior_free_traces"]
    lines = [
        "# sample-20329 First-Sketch Prefix Divergence",
        "",
        "Source: final checkpoint step 10966; first Sketch only. The saved baseline is BF16/FlashAttention with Cache OFF.",
        "Atom indices are zero-based. Positive margin means `<sx>` continuation beats the strongest legal exit.",
        "",
        "| Saved free trace | First difference | GT / predicted | Type | First numeric mismatch at aligned index |",
        "|---|---:|---|---|---|",
    ]
    for row in first:
        diff, numeric = (
            row["first_divergence"],
            row["first_numeric_at_same_position_after_drift"],
        )
        lines.append(
            f"| [{Path(row['path']).parents[3].name}]({row['path']}) | {diff['atom_index_zero_based']} | "
            f"`{diff['gt']}` / `{diff['predicted']}` | {diff['type']} | "
            f"{numeric['atom_index_zero_based'] if numeric else 'none'} (after first drift) |"
        )
    lines.extend(
        [
            "",
            "The first GT mismatch is the reference-plane Grammar Atom, before FRAME3 numeric generation. "
            "Saved free-run Curve margins do not share a GT prefix after that point.",
            "",
            "| Curves so far | Earlier GT probe | Saved Cache OFF | Saved Cache ACTION |",
            "|---:|---:|---:|---:|",
        ]
    )
    baseline = first[0]["curve_list_margins_by_curve_count"]
    optimized = first[1]["curve_list_margins_by_curve_count"] if len(first) > 1 else {}
    for count in range(1, 5):
        position = plan["cutpoints"][count - 1]
        gt = plan["prior_gt_decisions"].get(position)

        def number(row):
            return f"{row['margin']:+.3f}" if row else "unmeasured"

        lines.append(
            f"| {count} | {number(gt)} | {number(baseline.get(count))} | {number(optimized.get(count))} |"
        )
    lines.extend(
        [
            "",
            "GT first Sketch: four Curves; correct prefix cuts after Curves 1/2/3 at 33/43/53 Atoms. "
            "The GT closure decision is at 63 Atoms (`<es>`).",
            "",
        ]
    )
    if summary is None:
        lines.extend(
            [
                "GPU short continuations and live GT-prefix margins: **not yet run**. "
                "The user starts ACP manually. No generation or CAD commit is claimed.",
                "",
            ]
        )
        return "\n".join(lines)
    lines.extend(
        [
            "## Short Generation",
            "",
            "The three runs force only the stated *past* GT prefix, then use greedy model predictions and a live CAD Worker. "
            "One additional GT terminal prefix is scored only, without generation.",
            "",
            "| Seed after Curve | Prefix / new Atoms | First suffix drift (index/type) | Curve-list exit | Sketch closed / committed | Termination | Trace |",
            "|---:|---:|---:|---|---|---|---|",
        ]
    )
    for branch in summary["branches"]:
        if branch["score_only"]:
            continue
        exits = [
            row for row in branch["curve_list_decisions"] if row["prediction"] != "<sx>"
        ]
        exit_atom = exits[0]["prediction"] if exits else "none"
        drift = branch["first_generated_vs_gt_divergence"]
        drift_text = (
            f"{drift['atom_index_zero_based']}/{drift['type']}" if drift else "none"
        )
        lines.append(
            f"| {branch['seed']['after_curve']} | {branch['seed']['prefix_atoms']} / "
            f"{len(branch['generated_atoms'])} | {drift_text} | `{exit_atom}` | "
            f"{branch['closed_sketch']} / {branch['committed']} | "
            f"{branch['termination']} | [{branch['trace_file']}]({branch['trace_file']}) |"
        )
    lines.extend(
        [
            "",
            "## Matched Curve-list Decisions",
            "",
            "Matched by the same Loop and Curve count. Only the seed decision has an identical GT prefix; "
            "later generated numeric/record Atoms may differ.",
            "",
            "| Seed | After Curve | Live GT margin | Generated-branch margin | Delta | GT / branch top-1 | Identical prefix |",
            "|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in summary["matched_decisions"]:
        lines.append(
            f"| {row['seed_after_curve']} | {row['branch_after_curve']} | "
            f"{row['gt_live_margin']:+.3f} | {row['branch_margin']:+.3f} | "
            f"{row['branch_minus_gt_margin']:+.3f} | `{row['gt_live_top1']}` / "
            f"`{row['branch_top1']}` | {row['prefix_identical']} |"
        )
    lines.extend(
        [
            "",
            "The pre-existing B4 GT probe at 33/53/63 Atoms is also retained in summary.json. "
            "It uses a different conditioning path, so its margin is not silently treated as a matched live-prefix comparison.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--trace", type=Path, action="append")
    parser.add_argument("--gt-probe", type=Path, default=DEFAULT_GT_PROBE)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--b3-source", type=Path)
    parser.add_argument("--cad-python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-atoms", type=int, default=48)
    parser.add_argument("--branch-timeout-seconds", type=int, default=90)
    args = parser.parse_args()
    if args.max_new_atoms < 1 or args.branch_timeout_seconds < 1:
        parser.error("generation bounds must be positive")
    plan = inspect_inputs(args.manifest, args.trace or DEFAULT_TRACES, args.gt_probe)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output_dir / "offline-inspection.json",
        {
            key: value
            for key, value in plan.items()
            if key not in {"gt_action_atoms", "gt_descriptors", "images"}
        },
    )
    if args.inspect_only:
        (args.output_dir / "report.md").write_text(
            report_markdown(plan), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "offline_inspection": str(
                        args.output_dir / "offline-inspection.json"
                    ),
                    "first_divergence": plan["prior_free_traces"][0][
                        "first_divergence"
                    ],
                    "seeds": plan["seeds"],
                    "gpu_executed": False,
                }
            )
        )
        return

    import torch
    from scripts.benchmark_pointer_v06_freegen import (
        DEFAULT_B3,
        DEFAULT_CAD_PYTHON,
        DEFAULT_CHECKPOINT,
        _gpu_metadata,
        _load,
    )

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
        step != 10966
        or next(decoder.parameters()).dtype != torch.bfloat16
        or decoder.config._attn_implementation != "flash_attention_2"
    ):
        raise ValueError("expected final step-10966 BF16/FlashAttention checkpoint")
    model.eval()
    branches = []
    for seed in [*plan["seeds"], plan["terminal_control"]]:
        score_only = seed["after_curve"] == 4
        branch = run_branch(
            model, processor, labels, plan, seed, args, score_only=score_only
        )
        name = f"trace-after-curve-{seed['after_curve']}.json"
        branch["trace_file"] = name
        write_json(args.output_dir / name, branch)
        branches.append(branch)
        print(
            json.dumps(
                {
                    "seed_after_curve": seed["after_curve"],
                    "score_only": score_only,
                    "termination": branch["termination"],
                    "closed_sketch": branch["closed_sketch"],
                    "committed": branch["committed"],
                    "new_atoms": len(branch["generated_atoms"]),
                    "trace": str(args.output_dir / name),
                }
            ),
            flush=True,
        )
    anchors, matches = add_comparisons(plan, branches)
    revision = subprocess.run(
        [
            "git",
            f"--git-dir={WORKTREE_GIT_DIR}",
            f"--work-tree={ROOT}",
            "rev-parse",
            "HEAD",
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    summary = {
        "schema": "pointer-v06-prefix-divergence-v1",
        "sample_id": "sample-20329",
        "base_commit": BASE_COMMIT,
        "code_commit": revision,
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "numerics": "bf16-flash_attention_2",
        "qwen_cache": "off",
        "grammar_runtime": "reference",
        "limits": {
            "max_new_atoms": args.max_new_atoms,
            "branch_timeout_seconds": args.branch_timeout_seconds,
        },
        "gpu_environment": {**_gpu_metadata(device), **load_times},
        "prior_gt_decisions": plan["prior_gt_decisions"],
        "gt_live_anchors": anchors,
        "matched_decisions": matches,
        "branches": [
            {
                k: v
                for k, v in branch.items()
                if k not in {"decisions", "gt_prefix_atoms"}
            }
            for branch in branches
        ],
    }
    write_json(args.output_dir / "summary.json", summary)
    (args.output_dir / "report.md").write_text(
        report_markdown(plan, summary), encoding="utf-8"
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
