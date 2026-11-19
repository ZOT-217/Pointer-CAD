#!/usr/bin/env python3
"""Scan every selected causal state before allocating distributed model weights."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import sys

import ijson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.crs_pointercad.action_order import action_order
from models.crs_pointercad.encoders import (
    _CURVE_TYPES,
    _REFERENCE_GEOMETRY_TYPES,
    _RESOLVED_GEOMETRY_TYPES,
)
from scripts.train_provisional_v2_vlm import representative_entries, select_eval_actions


def geometry_types(state):
    """Mirror the three construction registry paths used by CandidateView."""
    for record in state["references"].values():
        semantic = record.get("geometry", record)
        if isinstance(semantic, dict):
            yield "resolved", semantic.get("type", semantic.get("geometry_type"))
    for record in state["sketch_references"].values():
        semantic = record.get("record", record)
        geometry = semantic.get("geometry", semantic)
        if isinstance(geometry, dict):
            yield (
                "sketch_reference",
                semantic.get(
                    "geometry_type", semantic.get("type", geometry.get("type"))
                ),
            )
    for record in state["profiles"].values():
        profile = record.get("geometry", record)
        for loop in profile.get("loops", ()):
            for curve in loop.get("curves", loop.get("profile_curves", ())):
                yield "profile_curve", curve.get("type")


def scan(entries, pairs, native_record_root):
    actions = defaultdict(set)
    for key, action in pairs:
        actions[key].add(action)
    counts, unsupported = defaultdict(Counter), []
    legal = {
        "resolved": set(_RESOLVED_GEOMETRY_TYPES),
        "sketch_reference": set(_REFERENCE_GEOMETRY_TYPES),
        "profile_curve": set(_CURVE_TYPES),
    }
    for entry in entries:
        key = tuple(entry["identity"])
        if key not in actions:
            continue
        pack = native_record_root / "records" / entry["record_id"] / "record.pack"
        with ZipFile(pack) as archive:
            for action in sorted(actions[key]):
                name = f"step-{action:06d}/state.json"
                if archive.getinfo(name).file_size > 64 << 20:
                    raise MemoryError(f"oversize causal state: {key} action {action}")
                state = json.loads(archive.read(name))
                if state["step_index"] != action:
                    raise ValueError(
                        f"causal state index mismatch: {key} action {action}"
                    )
                for category, kind in geometry_types(state):
                    counts[category][kind] += 1
                    if kind not in legal[category] and len(unsupported) < 20:
                        unsupported.append(
                            {
                                "identity": key,
                                "action_index": action,
                                "category": category,
                                "type": kind,
                            }
                        )
    return {
        "status": "FAIL" if unsupported else "PASS",
        "records": len(actions),
        "actions": sum(map(len, actions.values())),
        "types": {category: dict(row) for category, row in counts.items()},
        "unsupported_first_20": unsupported,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("A", "B", "C"), required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--provisional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.provisional / "provisional_manifest.json").read_text())
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    train_ids = {tuple(key) for key in split["train"]}
    validation_ids = {tuple(key) for key in split["validation"]}
    train = [
        entry for entry in manifest["entries"] if tuple(entry["identity"]) in train_ids
    ]
    if args.stage in {"A", "B"}:
        operations = {}
        with (args.corpus / "manifest.json").open("rb") as stream:
            for record in ijson.items(stream, "entries.item", use_float=True):
                key = tuple(
                    record[name]
                    for name in (
                        "dataset",
                        "sample_id",
                        "source_variant_id",
                        "approved_variant_id",
                    )
                )
                if key in train_ids:
                    operations[key] = record["feature_kind_sequence"]
        train = representative_entries(
            train,
            SimpleNamespace(operations=operations),
            128 if args.stage == "A" else 256,
        )
    train_pairs = action_order(train, 0, 20261012)
    if args.stage == "A":
        train_pairs = train_pairs[:16]
    heldout = select_eval_actions(
        manifest, validation_ids, 0 if args.stage == "A" else 128
    )
    needed = {key for key, _ in train_pairs + heldout}
    records = [
        entry for entry in manifest["entries"] if tuple(entry["identity"]) in needed
    ]
    result = scan(records, train_pairs + heldout, Path(manifest["native_record_root"]))
    result["stage"] = args.stage
    result["manifest_sha256"] = hashlib.sha256(
        (args.provisional / "provisional_manifest.json").read_bytes()
    ).hexdigest()
    result["split_sha256"] = hashlib.sha256(
        (args.provisional / "split_manifest.json").read_bytes()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(
            "selected Native V2 geometry types exceed the VLM encoder contract"
        )


if __name__ == "__main__":
    main()
