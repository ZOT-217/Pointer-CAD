"""Bounded pruning regression: append a disconnected copy of a real CAD branch.

This is an explicitly marked fixture, not an unchanged canonical corpus member.
Canonical files and the original record's selected result remain untouched.
"""

import argparse, json
from copy import deepcopy
from pathlib import Path
from cadquery2crs.crs.pruning import remap
from scripts.mixed500k_asset_reader import read_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--record", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    row = json.loads(a.manifest.read_text().splitlines()[a.record])
    source = read_json(row["assets"]["crs"])
    derived = deepcopy(source)
    if [e["type"] for e in source["sequence"]] != ["Sketch", "ExtrudeFeature"]:
        raise ValueError("fixture_requires_simple_two_action_source")
    ids = {}
    for table in ("features", "selections"):
        for key in source[table]:
            prefix, number = key.rsplit("_", 1)
            ids[key] = f"{prefix}_{int(number) + 100:06d}"
    for f in source["features"].values():
        for key in (
            list(f.get("profiles", {}) if f["type"] == "Sketch" else [])
            + list(f.get("references", {}))
            + [o["body"] for o in f.get("body_outputs", [])]
        ):
            prefix, number = key.rsplit("_", 1)
            ids[key] = f"{prefix}_{int(number) + 100:06d}"
    derived["features"].update(remap(source["features"], ids))
    derived["selections"].update(remap(source["selections"], ids))
    derived["sequence"] += [
        dict(e, index=i + len(source["sequence"]), feature=ids[e["feature"]])
        for i, e in enumerate(source["sequence"])
    ]
    path = a.output / "fixture-crs.json"
    path.write_text(json.dumps(derived, indent=2))
    original_key = row["record_key"]
    row["record_key"] = "pruning-fixture:" + original_key
    row["assets"]["crs"] = {"path": str(path.resolve())}
    row["action_count"] = len(derived["sequence"])
    row["operation_histogram"] = {
        op: 2 * n for op, n in row["operation_histogram"].items()
    }
    row["output_record"] = "records/000000"
    (a.output / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    (a.output / "fixture.json").write_text(
        json.dumps(
            dict(
                kind="disconnected_branch_fixture",
                source_record=original_key,
                source_actions=2,
                fixture_actions=4,
                expected_retained_actions=2,
                canonical_source_changed=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
