#!/usr/bin/env python3
"""Select a few fixed-E1 Sketches and ask canonical B3 for GT-prefix exits.

Run with the cadquery2crs Python environment.  Reads only selection.json and
the selected v0.6 overlays; --list-candidates reads the 128 E1 overlays.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

DEFAULT_SELECTION = Path(
    "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data/selection.json"
)
DEFAULT_B3 = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
)
CURVE_PATH = re.compile(r"^(.*\.loops\[(\d+)\]\.profile_curves\[(\d+)\])$")


def curve_lists(supervision):
    """Identify authored local Curve lists from B3 emission paths, not token guesses."""
    command = supervision["command"]
    tokens, descriptors = command["tokens"], command["emission_descriptors"]
    groups = defaultdict(list)
    for position, (atom, descriptor) in enumerate(zip(tokens, descriptors)):
        if atom != "<sx>":
            continue
        match = CURVE_PATH.fullmatch(descriptor["json_path"])
        if match:
            groups[
                (
                    descriptor["action_index"],
                    match.group(1).rsplit(".profile_curves[", 1)[0],
                )
            ].append((position, int(match.group(3)), match.group(1)))
    return {key: sorted(rows) for key, rows in groups.items()}


def next_after_curve(supervision, start, path, action_end):
    descriptors = supervision["command"]["emission_descriptors"]
    for position in range(start + 1, action_end):
        if not descriptors[position]["json_path"].startswith(path):
            return position
    raise ValueError(f"curve at {start} has no following Grammar decision")


def candidate_summary(row, root):
    supervision = json.loads((root / row["overlay"]).read_text())["supervision"]
    groups = curve_lists(supervision)
    counts = sorted(len(rows) for rows in groups.values())
    sketches = {action for action, _ in groups}
    return {
        "sample_id": row["identity"][1],
        "actions": row["actions"],
        "sketches": len(sketches),
        "curve_lists": counts,
        "eligible_lists": sum(count >= 3 for count in counts),
    }


def prepare_one(row, split, root, b3):
    from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
    from cadquery2crs.representation.parser_v03 import CausalGrammarV03
    from cadquery2crs.supervision.native_v2_overlay_v06 import (
        deserialize_native_v2_overlay_v06,
    )

    path = root / row["overlay"]
    overlay = deserialize_native_v2_overlay_v06(path.read_bytes())
    supervision = json.loads(path.read_text())["supervision"]
    command = supervision["command"]
    tokens = command["tokens"]
    boundaries = {item["action_index"]: item for item in command["action_boundaries"]}
    labels = {target["position"]: target for target in supervision["grammar_targets"]}
    authored = overlay.parser_bindings()
    decisions = []
    for (action_index, loop_path), curves in sorted(curve_lists(supervision).items()):
        if len(curves) < 3:
            continue  # Three distinct early/penultimate/exit decisions require >=3 curves.
        picks = (
            (0, "early_continue"),
            (len(curves) - 2, "penultimate_continue"),
            (len(curves) - 1, "gt_exit"),
        )
        for curve_index, role in picks:
            start, ordinal, curve_path = curves[curve_index]
            position = next_after_curve(
                supervision, start, curve_path, boundaries[action_index]["end"]
            )
            target = labels.get(position)
            if target is None or target["label"] != tokens[position]:
                raise ValueError(
                    f"Grammar target shift mismatch at {row['identity'][1]}:{position}"
                )
            # B3 sees only bindings already encountered by this GT prefix.
            bindings = CausalBindingsV02(
                authored.execution_id,
                tuple(
                    bank
                    for bank in authored.banks
                    if bank.snapshot_step <= action_index
                ),
                tuple(
                    pointer
                    for pointer in authored.pointers
                    if pointer.position < position
                ),
            )
            grammar = CausalGrammarV03(
                bindings,
                action_offset=supervision["execution"]["action_offset"],
                profile_count=supervision["execution"]["profile_count"],
                reference_count=supervision["execution"]["reference_count"],
                feature_counts=dict(supervision["execution"]["feature_counts"]),
            )
            grammar.tokens = list(tokens[:position])
            decision = grammar.next_decision()
            if decision is None or decision.category != "grammar":
                raise ValueError(
                    f"expected B3 Grammar decision at {row['identity'][1]}:{position}"
                )
            legal = list(decision.choices)
            if tokens[position] not in legal or "<sx>" not in legal:
                raise ValueError(
                    f"GT target/continue branch not legal at {row['identity'][1]}:{position}"
                )
            if (role == "gt_exit") == (tokens[position] == "<sx>"):
                raise ValueError(
                    f"curve-list role disagrees with GT at {row['identity'][1]}:{position}"
                )
            decisions.append(
                {
                    "sample_id": row["identity"][1],
                    "split": split,
                    "action_index": action_index,
                    "sketch_feature": boundaries[action_index]["feature_id"],
                    "loop_path": loop_path,
                    "curve_count": len(curves),
                    "curve_number_after": ordinal + 1,
                    "decision_role": role,
                    "command_position": position,
                    "action_prefix_atoms": position - boundaries[action_index]["start"],
                    "gt_next_atom": tokens[position],
                    "gt_label_index": target["label_index"],
                    "legal_candidates": legal,
                    "legal_exit_candidates": [atom for atom in legal if atom != "<sx>"],
                    "continue_atom": "<sx>",
                }
            )
    if not decisions:
        raise ValueError(f"{row['identity'][1]} has no eligible Sketch Curve list")
    return {
        "sample_id": row["identity"][1],
        "split": split,
        "identity": row["identity"],
        "overlay": str(path),
        "sketch_actions": sorted({d["action_index"] for d in decisions}),
        "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
    parser.add_argument("--list-candidates", action="store_true")
    parser.add_argument("--e1-sample-id", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.b3_source / "src"))
    selection = json.loads(args.selection.read_text())
    root = Path(selection.get("overlay_root", args.selection.parent)).resolve()
    if args.list_candidates:
        for row in selection["validation_records"]:
            item = candidate_summary(row, root)
            if item["eligible_lists"]:
                print(json.dumps(item, sort_keys=True))
        return
    if not 5 <= len(args.e1_sample_id) <= 10 or len(set(args.e1_sample_id)) != len(
        args.e1_sample_id
    ):
        parser.error("supply 5-10 distinct --e1-sample-id values")
    if args.output is None:
        parser.error("--output is required when preparing a manifest")
    e1 = {row["identity"][1]: row for row in selection["validation_records"]}
    train = {row["identity"][1]: row for row in selection["records"]}
    if "sample-20329" not in train or any(
        sample_id not in e1 for sample_id in args.e1_sample_id
    ):
        raise ValueError(
            "diagnostic or selected E1 sample is not in the canonical selection"
        )
    records = [
        prepare_one(train["sample-20329"], "train_diagnostic", root, args.b3_source)
    ]
    records.extend(
        prepare_one(e1[sample_id], "fixed_e1", root, args.b3_source)
        for sample_id in args.e1_sample_id
    )
    result = {
        "schema": "pointer-v06-termination-probe-v1",
        "selection": str(args.selection),
        "b3_source": str(args.b3_source),
        "records": records,
        "decision_count": sum(len(row["decisions"]) for row in records),
        "teacher_forcing": "GT Action prefix physically truncated at each decision; no future GT input",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "samples": len(records),
                "decisions": result["decision_count"],
            }
        )
    )


if __name__ == "__main__":
    main()
