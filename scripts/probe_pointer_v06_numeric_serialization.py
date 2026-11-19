#!/usr/bin/env python3
"""Score four fixed sample-20329 Sketch prefixes to separate value/text effects."""

from __future__ import annotations

import argparse
import copy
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
    write_json,
)

DEFAULT_BASELINE_TRACE = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/"
    "trace-after-curve-3.json"
)
DEFAULT_CHECKPOINT = Path(
    "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training/"
    "train2k-ddp2-owner-state-context/step-00010966.pt"
)
DEFAULT_B3 = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
)
DEFAULT_CAD_PYTHON = Path("/root/miniconda/envs/cadquery2crs/bin/python")
DEFAULT_OUTPUT = Path(
    "/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-serialization-20329-20261024"
)
SCALAR_POSITIONS = (56, 58, 60, 62)
PREFIX_ATOMS = 63
SCALAR_ROLES = ("start_point.x", "start_point.y", "end_point.x", "end_point.y")
CONDITIONS = (
    ("A", "gt_values_short", "gt", "short"),
    ("B", "gt_values_long", "gt", "long"),
    ("C", "baseline_predicted_values_short", "predicted", "short"),
    ("D", "baseline_predicted_values_long", "predicted", "long"),
)


def _format_number(value: float, style: str) -> str:
    if style == "short":
        return repr(float(value))
    if style == "long":
        return format(float(value), ".17g")
    raise ValueError(f"unsupported numeric style: {style}")


def _build_conditions(plan, baseline_trace_path):
    baseline = json.loads(Path(baseline_trace_path).read_text(encoding="utf-8"))
    if (
        baseline.get("seed", {}).get("prefix_atoms") != 53
        or baseline.get("seed", {}).get("after_curve") != 3
        or baseline.get("qwen_cache") != "off"
        or baseline.get("decoder_numerics") != "bf16-flash_attention_2"
    ):
        raise ValueError(
            "baseline Trace must be the saved Atom-53 BF16 FlashAttention/cache-off branch"
        )
    generated = baseline.get("generated_atoms", [])
    gt_atoms = list(plan["gt_action_atoms"])
    if len(gt_atoms) <= PREFIX_ATOMS or gt_atoms[63] != "<es>":
        raise ValueError("expected a 63-Atom first Sketch prefix followed by GT <es>")
    if len(generated) < 11 or [
        generated[position] for position in (0, 1, 2, 4, 6, 8, 10)
    ] != ["<sx>", "<line>", "<lv>", "<lv>", "<lv>", "<lv>", "<sx>"]:
        raise ValueError(
            f"baseline Trace does not contain the expected fourth-Line prefix: {generated[:11]}"
        )

    predicted_values = [generated[position - 53] for position in SCALAR_POSITIONS]
    gt_values = [gt_atoms[position] for position in SCALAR_POSITIONS]
    for role, value in zip(
        (*SCALAR_ROLES, *SCALAR_ROLES), (*gt_values, *predicted_values)
    ):
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"non-numeric {role} value in diagnostic source: {value!r}"
            ) from exc
        if not math.isfinite(parsed):
            raise ValueError(f"non-finite {role} value in diagnostic source: {value!r}")

    values_by_source = {"gt": gt_values, "predicted": predicted_values}
    rows = []
    for code, name, source, style in CONDITIONS:
        atoms = gt_atoms[:PREFIX_ATOMS]
        scalar_texts = [
            _format_number(float(value), style) for value in values_by_source[source]
        ]
        for position, text in zip(SCALAR_POSITIONS, scalar_texts):
            atoms[position] = text
        rows.append(
            {
                "condition": code,
                "name": name,
                "numeric_source": source,
                "format": style,
                "prefix_atoms": atoms,
                "scalar_texts": scalar_texts,
                "scalar_values": [float(value) for value in values_by_source[source]],
                "scalar_positions": list(SCALAR_POSITIONS),
                "scalar_roles": list(SCALAR_ROLES),
                "score_position": PREFIX_ATOMS,
                "score_target_gt_atom": gt_atoms[PREFIX_ATOMS],
                "baseline_trace": str(baseline_trace_path),
            }
        )

    for index in range(4):
        if rows[0]["scalar_values"][index] != rows[1]["scalar_values"][index]:
            raise AssertionError("A/B must preserve exact GT float values")
        if rows[2]["scalar_values"][index] != rows[3]["scalar_values"][index]:
            raise AssertionError(
                "C/D must preserve exact baseline-predicted float values"
            )
    reference_atoms = rows[0]["prefix_atoms"]
    for row in rows[1:]:
        for position, (left, right) in enumerate(
            zip(reference_atoms, row["prefix_atoms"])
        ):
            if position not in SCALAR_POSITIONS and left != right:
                raise AssertionError(
                    f"condition {row['condition']} changes nonnumeric Atom {position}"
                )
    return rows


def _load_b3_parser(b3_source):
    source = Path(b3_source) / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"B3 source tree has no src directory: {source}")
    sys.path.insert(0, str(source))
    from cadquery2crs.representation.parser_v03 import (
        CausalGrammarV03,
        PointerTokenStreamV03,
        parse_program_v03,
    )
    from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
    from cadquery2crs.crs.geometry.profiles import ordered_curves

    return (
        CausalGrammarV03,
        CausalBindingsV02,
        PointerTokenStreamV03,
        parse_program_v03,
        ordered_curves,
    )


def _distance(left, right):
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


def _point_tuple(point):
    return (float(point.x), float(point.y), float(point.z))


def _segment_intersection(left, right, epsilon=1e-12):
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    a, b = left
    c, d = right
    ab_c, ab_d = cross(a, b, c), cross(a, b, d)
    cd_a, cd_b = cross(c, d, a), cross(c, d, b)
    if (
        (ab_c > epsilon and ab_d < -epsilon) or (ab_c < -epsilon and ab_d > epsilon)
    ) and (
        (cd_a > epsilon and cd_b < -epsilon) or (cd_a < -epsilon and cd_b > epsilon)
    ):
        return True

    def on_segment(start, end, point, area):
        return (
            abs(area) <= epsilon
            and min(start[0], end[0]) - epsilon
            <= point[0]
            <= max(start[0], end[0]) + epsilon
            and min(start[1], end[1]) - epsilon
            <= point[1]
            <= max(start[1], end[1]) + epsilon
        )

    return (
        on_segment(a, b, c, ab_c)
        or on_segment(a, b, d, ab_d)
        or on_segment(c, d, a, cd_a)
        or on_segment(c, d, b, cd_b)
    )


def _line_mapping(curve):
    return {
        "type": "Line3D",
        "start_point": {
            "x": curve.start_point.x,
            "y": curve.start_point.y,
            "z": curve.start_point.z,
        },
        "end_point": {
            "x": curve.end_point.x,
            "y": curve.end_point.y,
            "z": curve.end_point.z,
        },
    }


def _geometry_for_condition(condition, b3_source):
    (grammar_type, binding_type, stream_type, parse_program, ordered_curves) = (
        _load_b3_parser(b3_source)
    )
    bindings = binding_type("numeric-content-serialization-first-sketch", ())
    grammar = grammar_type(bindings)
    grammar.tokens = list(condition["prefix_atoms"])
    pending = grammar.next_decision()
    if (
        pending is None
        or pending.category != "grammar"
        or "<sx>" not in pending.choices
        or "<es>" not in pending.choices
    ):
        raise ValueError(
            f"condition {condition['condition']} is not at the expected Curve-list decision"
        )
    # These two delimiters complete only the CPU parser's diagnostic record.
    # The model receives prefix_atoms alone, with neither delimiter appended.
    tokens = [*condition["prefix_atoms"], "<es>", "<em>"]
    parsed = parse_program(
        stream_type(tuple(tokens)), bindings=bindings, require_results=False
    )
    action = parsed.actions[0]
    profiles = next(argument for argument in action.args if argument.slot == "profiles")
    profile = profiles.items[0].value
    loop = profile.loops[0]
    if len(loop.curves) != 4 or any(
        type(curve).__name__ != "Line3D" for curve in loop.curves
    ):
        raise ValueError(
            "B3 Parser did not yield the expected four-Line first Sketch Loop"
        )

    points = [
        (_point_tuple(curve.start_point), _point_tuple(curve.end_point))
        for curve in loop.curves
    ]
    adjacent_gaps = [
        _distance(points[index][1], points[index + 1][0]) for index in range(3)
    ]
    closure_gap = _distance(points[-1][1], points[0][0])
    lengths = [_distance(start, end) for start, end in points]
    nonadjacent_intersections = []
    segments = [(start[:2], end[:2]) for start, end in points]
    for left in range(len(segments)):
        for right in range(left + 1, len(segments)):
            if right == left + 1 or (left == 0 and right == len(segments) - 1):
                continue
            if _segment_intersection(segments[left], segments[right]):
                nonadjacent_intersections.append([left, right])

    assembly_error = None
    try:
        ordered = ordered_curves([_line_mapping(curve) for curve in loop.curves])
        assembled = len(ordered) == len(loop.curves)
    except ValueError as exc:
        assembled = False
        assembly_error = str(exc)
    scalar_round_trip = []
    last_line = loop.curves[-1]
    observed_values = [
        last_line.start_point.x,
        last_line.start_point.y,
        last_line.end_point.x,
        last_line.end_point.y,
    ]
    for index, (position, text, expected) in enumerate(
        zip(SCALAR_POSITIONS, condition["scalar_texts"], condition["scalar_values"])
    ):
        observed = float(observed_values[index])
        if observed.hex() != float(expected).hex():
            raise AssertionError(
                f"condition {condition['condition']} scalar {index} changed value in parser"
            )
        scalar_round_trip.append(
            {
                "atom_position": position,
                "role": SCALAR_ROLES[index],
                "text": text,
                "parsed_float": observed,
                "parsed_float_hex": observed.hex(),
                "matches_expected_float": observed == expected,
            }
        )
    return {
        "condition": condition["condition"],
        "numeric_source": condition["numeric_source"],
        "unit_note": "coordinates are reported in the stored Sketch-local numeric units; no conversion applied",
        "profile_id": profile.profile_id,
        "loop_id": loop.loop_id,
        "legal_candidates": list(pending.choices),
        "parser_only_closure_delimiters": ["<es>", "<em>"],
        "parser_only_closure_delimiters_sent_to_model": False,
        "curve_types": [type(curve).__name__ for curve in loop.curves],
        "curves_local_xyz": [
            {"start": list(start), "end": list(end)} for start, end in points
        ],
        "parser_scalar_round_trip": scalar_round_trip,
        "adjacent_endpoint_gaps": adjacent_gaps,
        "first_to_last_closure_gap": closure_gap,
        "b3_endpoint_connect_tolerance": 1e-9,
        "b3_ordered_curve_assembly_succeeded": assembled,
        "b3_ordered_curve_assembly_error": assembly_error,
        "line_lengths": lengths,
        "minimum_line_length": min(lengths),
        "degenerate_lines_le_1e-12": [
            index for index, length in enumerate(lengths) if length <= 1e-12
        ],
        "near_zero_lines_le_1e-9": [
            index for index, length in enumerate(lengths) if length <= 1e-9
        ],
        "nonadjacent_segment_intersections": nonadjacent_intersections,
    }


def _token_pieces(tokenizer, token_ids):
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if convert is None:
        return None
    pieces = convert(list(token_ids))
    return [pieces] if isinstance(pieces, str) else list(pieces)


def _tokenize_conditions(conditions, collator):
    rows = []
    for condition in conditions:
        scalars = []
        for position, role, text, value in zip(
            SCALAR_POSITIONS,
            SCALAR_ROLES,
            condition["scalar_texts"],
            condition["scalar_values"],
        ):
            ids = collator._encode_atom(text)
            scalars.append(
                {
                    "atom_position": position,
                    "role": role,
                    "text": text,
                    "parsed_float": float(text),
                    "expected_float": value,
                    "same_float": float(text) == value,
                    "subtoken_count": len(ids),
                    "subtoken_ids": ids,
                    "subtokens": _token_pieces(collator.tokenizer, ids),
                }
            )
        rows.append(
            {
                "condition": condition["condition"],
                "name": condition["name"],
                "scalar_subtokens": scalars,
                "prefix_action_subtoken_count": sum(
                    len(collator._encode_atom(atom))
                    for atom in condition["prefix_atoms"]
                ),
                "qwen_prefix_atom_count": len(condition["prefix_atoms"]),
            }
        )
    by_id = {row["condition"]: row for row in rows}
    for left, right in (("A", "B"), ("C", "D")):
        lhs, rhs = by_id[left]["scalar_subtokens"], by_id[right]["scalar_subtokens"]
        if any(
            x["same_float"] is not True
            or y["same_float"] is not True
            or x["expected_float"] != y["expected_float"]
            for x, y in zip(lhs, rhs)
        ):
            raise AssertionError(
                f"{left}/{right} numeric values are not exactly paired"
            )
        if not any(
            x["text"] != y["text"] and x["subtoken_ids"] != y["subtoken_ids"]
            for x, y in zip(lhs, rhs)
        ):
            raise AssertionError(
                f"{left}/{right} has no actual tokenizer-level serialization difference"
            )
    return rows


def _cpu_diagnostics(plan, baseline_trace, b3_source, collator, cad_python):
    conditions = _build_conditions(plan, baseline_trace)
    # B3 imports cadquery; use its existing CPU environment instead of adding CAD
    # packages to the Qwen environment. This performs no OCC execution or replay.
    worker_code = """import json, sys
sys.path.insert(0, sys.argv[1])
from scripts.probe_pointer_v06_numeric_serialization import _geometry_for_condition
payload = json.load(sys.stdin)
result = [_geometry_for_condition(row, sys.argv[2]) for row in payload]
print(json.dumps(result, allow_nan=False))
"""
    completed = subprocess.run(
        [str(cad_python), "-c", worker_code, str(ROOT), str(b3_source)],
        input=json.dumps(conditions, allow_nan=False),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    geometry = json.loads(completed.stdout)
    if (
        len(geometry) != 4
        or len({tuple(row["legal_candidates"]) for row in geometry}) != 1
    ):
        raise AssertionError(
            "B3 CPU parser returned different decision sites across conditions"
        )
    tokenization = _tokenize_conditions(conditions, collator)
    return conditions, geometry, tokenization


def _write_report(summary):
    lines = [
        "# B+ v0.6 Numeric Content vs Serialization",
        "",
        f"sample-20329 first Sketch; checkpoint step {summary['global_step']}; "
        f"{summary['numerics']}; Cache {summary['qwen_cache']}; score-only at Atom 63.",
        "Each condition supplies exactly the first 63 Atoms, so the future GT `<es>` is not input. "
        "All nonnumeric Atoms are held fixed. Short/long members of each pair parse to identical Python floats.",
        "Serialization changes subtoken content/count/positions together; this comparison cannot isolate length alone.",
        "",
        "| Condition | Scalar source / format | Values at positions 56,58,60,62 | Prefix subtokens | `<sx>` logit | `<es>` logit | `<sx>-<es>` | Top-1 | `<es>` legal | Decision position | Warm s |",
        "|---|---|---|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in summary["results"]:
        decision = row["decision"]
        scalar_values = ", ".join(row["scalar_texts"])
        lines.append(
            f"| {row['condition']} | {row['numeric_source']} / {row['format']} | `{scalar_values}` | "
            f"{row['prefix_action_subtoken_count']} | {decision['sx_logit']:.6f} | "
            f"{decision['es_logit']:.6f} | {decision['sx_minus_es_logit']:+.6f} | "
            f"`{decision['top1']}` | {decision['es_legal']} | {decision['action_atom_position']} | "
            f"{row['warm_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Pair Effects",
            "",
            "| Contrast | Continue-minus-`<es>` change | Interpretation |",
            "|---|---:|---|",
        ]
    )
    by_id = {row["condition"]: row for row in summary["results"]}
    for left, right, label in (
        ("A", "B", "GT values: long minus short serialization"),
        ("C", "D", "predicted values: long minus short serialization"),
        ("A", "C", "short format: predicted minus GT content"),
        ("B", "D", "long format: predicted minus GT content"),
    ):
        delta = (
            by_id[right]["decision"]["sx_minus_es_logit"]
            - by_id[left]["decision"]["sx_minus_es_logit"]
        )
        lines.append(
            f"| {left} vs {right} ({label}) | {delta:+.6f} | same position/candidate set |"
        )
    lines.extend(
        [
            "",
            "## Sketch Geometry",
            "",
            "Coordinates are the B3 Parser's local Sketch values; no scale conversion is applied.",
            "The generated-value row is a hybrid diagnostic with GT Curves 1–3 and the baseline model's predicted Curve 4.",
            "B3's ordered curve assembly uses a 1e-9 endpoint join tolerance. Geometry gaps do not establish why the model chose continue.",
            "",
            "| Condition | Curve 3 end -> Curve 4 start | Curve 4 end -> Curve 1 start | Curve 4 length | B3 curve assembly | Nonadjacent intersections |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for row in summary["geometry"]:
        gaps = row["adjacent_endpoint_gaps"]
        lines.append(
            f"| {row['condition']} | {gaps[2]:.9g} | {row['first_to_last_closure_gap']:.9g} | "
            f"{row['line_lengths'][3]:.9g} | {row['b3_ordered_curve_assembly_succeeded']} | "
            f"{len(row['nonadjacent_segment_intersections'])} |"
        )
    lines.extend(
        [
            "",
            "## Status",
            "",
            f"GPU scoring wall time (four conditions): {summary.get('scoring_wall_seconds')} s.",
            "No free-running generation or CAD commit was attempted; these are fixed-prefix logit scores.",
            f"Checkpoint: `{summary['checkpoint']}`; code commit: `{summary['code_commit']}`.",
            "",
        ]
    )
    for row in summary["results"]:
        lines.append(f"- [{row['condition']} trace]({row['trace']})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--baseline-trace", type=Path, default=DEFAULT_BASELINE_TRACE)
    parser.add_argument("--gt-probe", type=Path, default=DEFAULT_GT_PROBE)
    parser.add_argument("--trace", type=Path, action="append")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
    parser.add_argument("--cad-python", type=Path, default=DEFAULT_CAD_PYTHON)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--branch-timeout-seconds", type=int, default=180)
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="validate value pairs, tokenizer ids, B3 parsing and geometry without loading the checkpoint",
    )
    args = parser.parse_args()
    if args.branch_timeout_seconds < 1:
        parser.error("branch-timeout-seconds must be positive")

    plan = inspect_inputs(args.manifest, args.trace or DEFAULT_TRACES, args.gt_probe)
    from scripts.pointer_v05_scaleup_common import MODEL
    from transformers import AutoProcessor
    from models.crs_pointercad.sequence import Stage2QwenCollator

    if args.cpu_check:
        processor = AutoProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False
        )
        collator = Stage2QwenCollator(processor, grammar_vocabulary={})
        conditions, geometry, tokenization = _cpu_diagnostics(
            plan, args.baseline_trace, args.b3_source, collator, args.cad_python
        )
        print(
            json.dumps(
                {
                    "gpu_executed": False,
                    "sample_id": plan["sample_id"],
                    "conditions": [
                        {
                            key: row[key]
                            for key in (
                                "condition",
                                "name",
                                "numeric_source",
                                "format",
                                "scalar_texts",
                                "scalar_values",
                                "score_position",
                                "score_target_gt_atom",
                            )
                        }
                        for row in conditions
                    ],
                    "tokenization": tokenization,
                    "geometry": geometry,
                },
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite nonempty output directory: {args.output_dir}"
        )
    import torch

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError(
            "the score probe requires a manually allocated ACP CUDA device"
        )
    torch.cuda.set_device(device)

    from scripts.benchmark_pointer_v06_freegen import _gpu_metadata, _load

    started = time.perf_counter()
    model, labels, processor, step, load_times = _load(args.checkpoint, device)
    decoder = model.base_model.model
    if (
        step != 10966
        or next(decoder.parameters()).dtype != torch.bfloat16
        or decoder.config._attn_implementation != "flash_attention_2"
    ):
        raise ValueError("expected final step-00010966 BF16/FlashAttention checkpoint")
    model.eval()
    context_capacity = int(decoder.config.max_position_embeddings)
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary={atom: index for index, atom in enumerate(labels)}
    )
    conditions, geometry, tokenization = _cpu_diagnostics(
        plan, args.baseline_trace, args.b3_source, collator, args.cad_python
    )

    result_rows = []
    score_started = time.perf_counter()
    seed = {"after_curve": 4, "prefix_atoms": PREFIX_ATOMS, "gt_next": "<es>"}
    for condition, token_row in zip(conditions, tokenization):
        branch_plan = copy.copy(plan)
        branch_plan["gt_action_atoms"] = list(condition["prefix_atoms"]) + list(
            plan["gt_action_atoms"][PREFIX_ATOMS:]
        )
        branch_args = argparse.Namespace(
            max_new_atoms=1,
            max_qwen_tokens=context_capacity,
            branch_timeout_seconds=args.branch_timeout_seconds,
            cad_python=args.cad_python,
            b3_source=args.b3_source,
            numeric_feedback_format="raw",
        )
        branch_started = time.perf_counter()
        trace = run_branch(
            model,
            processor,
            labels,
            branch_plan,
            seed,
            branch_args,
            score_only=True,
            capture_prefix_numeric_positions=SCALAR_POSITIONS,
        )
        trace_name = f"trace-{condition['condition']}-{condition['name']}.json"
        trace["trace_file"] = trace_name
        trace["condition"] = condition["condition"]
        write_json(args.output_dir / trace_name, trace)

        sites = trace["curve_list_decisions"]
        if (
            trace["termination"] != "score_only"
            or trace.get("failure") is not None
            or len(sites) != 1
            or trace.get("generated_atoms") is None
        ):
            raise RuntimeError(
                f"condition {condition['condition']} did not yield one fixed-prefix score"
            )
        site = sites[0]
        logits = {row["atom"]: row["logit"] for row in site["legal_logits"]}
        if "<sx>" not in logits or "<es>" not in logits:
            raise RuntimeError(
                f"condition {condition['condition']} has no continue/exit pair"
            )
        captured = trace.get("prefix_numeric_subtokens", [])
        expected_ids = [item["subtoken_ids"] for item in token_row["scalar_subtokens"]]
        actual_ids = [item["token_ids"] for item in captured]
        if [item["atom_position"] for item in captured] != list(
            SCALAR_POSITIONS
        ) or actual_ids != expected_ids:
            raise AssertionError(
                f"condition {condition['condition']} changed numeric token IDs on the live prefix path"
            )
        if trace["gt_prefix_atoms"] != condition["prefix_atoms"]:
            raise AssertionError(
                f"condition {condition['condition']} did not use its specified 63-Atom prefix"
            )
        if site["action_atom_position"] != PREFIX_ATOMS or site["after_curve"] != 4:
            raise AssertionError(
                f"condition {condition['condition']} scored a different decision position"
            )

        result_rows.append(
            {
                "condition": condition["condition"],
                "name": condition["name"],
                "numeric_source": condition["numeric_source"],
                "format": condition["format"],
                "scalar_positions": list(SCALAR_POSITIONS),
                "scalar_roles": list(SCALAR_ROLES),
                "scalar_texts": condition["scalar_texts"],
                "scalar_values": condition["scalar_values"],
                "prefix_atoms": PREFIX_ATOMS,
                "prefix_action_subtoken_count": token_row[
                    "prefix_action_subtoken_count"
                ],
                "qwen_context_tokens_at_decision": site["qwen_context_tokens"],
                "actual_prefix_scalar_token_ids": captured,
                "tokenization": token_row["scalar_subtokens"],
                "decision": {
                    "action_atom_position": site["action_atom_position"],
                    "after_curve": site["after_curve"],
                    "gt_atom": "<es>",
                    "top1": trace["generated_atoms"][0],
                    "sx_logit": logits["<sx>"],
                    "es_logit": logits["<es>"],
                    "sx_minus_es_logit": logits["<sx>"] - logits["<es>"],
                    "continue_minus_best_exit_logit": site["margin"],
                    "es_rank": next(
                        row["rank"]
                        for row in site["legal_logits"]
                        if row["atom"] == "<es>"
                    ),
                    "legal_candidates": [row["atom"] for row in site["legal_logits"]],
                    "es_legal": True,
                },
                "warm_seconds": trace["wall_seconds"],
                "branch_seconds_including_serialization": time.perf_counter()
                - branch_started,
                "qwen_telemetry": trace["qwen_telemetry"],
                "trace": trace_name,
            }
        )
        print(
            json.dumps(
                {
                    "condition": condition["condition"],
                    "top1": trace["generated_atoms"][0],
                    "sx_minus_es": result_rows[-1]["decision"]["sx_minus_es_logit"],
                    "warm_seconds": trace["wall_seconds"],
                    "trace": trace_name,
                }
            ),
            flush=True,
        )

    scoring_wall_seconds = time.perf_counter() - score_started
    candidate_sets = [
        tuple(sorted(row["decision"]["legal_candidates"])) for row in result_rows
    ]
    if any(candidates != candidate_sets[0] for candidates in candidate_sets[1:]):
        raise AssertionError(
            "Worker returned different legal Grammar candidates across controlled conditions"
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
        "schema": "pointer-v06-numeric-content-serialization-v1",
        "sample_id": "sample-20329",
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "code_commit": revision,
        "numerics": "bf16-flash_attention_2",
        "qwen_cache": "off",
        "grammar_runtime": "reference",
        "decoding": "score_only_greedy_top1",
        "fixed_prefix_atoms": PREFIX_ATOMS,
        "decision_action_atom_position": PREFIX_ATOMS,
        "future_grammar_atoms_in_model_input": False,
        "content_source_note": "C/D use the four values actually emitted by the saved baseline free-running Atom-53 trace",
        "serialization_note": "repr(float) and .17g parse to equal floats; token content/count/positions all change together",
        "baseline_trace": str(args.baseline_trace),
        "model_context_capacity": context_capacity,
        "branch_timeout_seconds": args.branch_timeout_seconds,
        "gpu_environment": {**_gpu_metadata(device), **load_times},
        "checkpoint_processor_load_and_setup_seconds": time.perf_counter()
        - started
        - scoring_wall_seconds,
        "scoring_wall_seconds": scoring_wall_seconds,
        "geometry": geometry,
        "tokenization": tokenization,
        "results": result_rows,
    }
    write_json(args.output_dir / "summary.json", summary)
    with (args.output_dir / "results.jsonl").open("x", encoding="utf-8") as stream:
        for row in result_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "report.md").write_text(_write_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": str(args.output_dir / "summary.json"),
                "report": str(args.output_dir / "report.md"),
                "scoring_wall_seconds": scoring_wall_seconds,
                "gpu_executed": True,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
