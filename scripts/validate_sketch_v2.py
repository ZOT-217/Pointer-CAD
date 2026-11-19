#!/usr/bin/env python3
"""Compile a new bounded Dev cohort, without Native regeneration or OCC replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.crs_pointercad.sketch_v2 import VERSION, compile_overlay_v2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=96)
    p.add_argument(
        "--write-smoke-index",
        action="store_true",
        help="publish a disjoint diagnostic-only index from this new Dev cohort",
    )
    a = p.parse_args()
    if not 1 <= a.limit <= 96:
        p.error("bounded validation accepts 1..96 records")
    a.output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(a.selection.read_text())
    rows = selection["development_records"][: a.limit]
    root = Path(selection["overlay_root"])
    manifest, results, types, smoke_rows = [], [], Counter(), []
    total_compile = 0.0
    for row in rows:
        path = root / row["overlay"]
        overlay = json.loads(path.read_text())
        before = time.perf_counter()
        v2 = compile_overlay_v2(overlay)
        elapsed = time.perf_counter() - before
        total_compile += elapsed
        s = v2["supervision"]
        old = overlay["supervision"]
        for t in s["command"]["record_layouts"]:
            if ".profile_curves[" in t["json_path"]:
                types[t["record_type"]] += 1
        for before_ptr, after in zip(old["pointer_targets"], s["pointer_targets"]):
            assert before_ptr["target_candidate"] == after["target_candidate"]
            assert before_ptr["target_index"] == after["target_index"]
            assert (
                after["position"]
                == s["position_map"]["boundaries"][before_ptr["position"]]
            )
        dest = a.output / "overlays" / row["identity"][1] / "v2.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as f:
            json.dump(v2, f, separators=(",", ":"))
        manifest.append({**row, "original_overlay": str(path), "v2_overlay": str(dest)})
        smoke_rows.append(
            {
                **row,
                "overlay": str(dest.relative_to(a.output)),
                "command_atoms": len(s["command"]["tokens"]),
            }
        )
        results.append(
            {
                "identity": row["identity"],
                "legacy_atoms": len(old["command"]["tokens"]),
                "v2_atoms": len(s["command"]["tokens"]),
                "compile_seconds": elapsed,
                "shared_references": sum(
                    not t["definition"] for t in s["vertex_topology"]
                ),
                "pointer_sites_checked": len(s["pointer_targets"]),
                "fallbacks": s["sketch_fallbacks"],
            }
        )
        print(
            row["identity"][1], results[-1]["v2_atoms"], round(elapsed, 3), flush=True
        )
    report = {
        "cohort": "NEW first 96 Internal Dev records; original audit cohort unavailable",
        "records": len(results),
        "compiler_seconds_excluding_io": total_compile,
        "legacy_atoms": sum(r["legacy_atoms"] for r in results),
        "v2_atoms": sum(r["v2_atoms"] for r in results),
        "curve_types": dict(types),
        "pointer_sites_checked": sum(r["pointer_sites_checked"] for r in results),
        "results": results,
    }
    (a.output / "sample-manifest.json").write_text(json.dumps(manifest, indent=2))
    (a.output / "compile-results.json").write_text(json.dumps(report, indent=2))
    if a.write_smoke_index:
        if len(smoke_rows) < 2:
            p.error("smoke index requires at least two records")
        train, validation, development = smoke_rows[:1], smoke_rows[1:2], smoke_rows[2:]
        index = {
            **selection,
            "sketch_version": VERSION,
            "selection_purpose": "smoke",
            "selection_strategy": "diagnostic interface smoke only; sampled from Internal Dev, not production training",
            "source_selection": str(a.selection.resolve()),
            "overlay_root": str(a.output.resolve()),
            "records": train,
            "validation_records": validation,
            "development_records": development,
            "test_records": [],
            "distinct_train_records": len(train),
            "fixed_validation_records": len(validation),
            "fit_record_identities": [r["identity"] for r in train],
            "actions_per_epoch": sum(r["actions"] for r in train),
            "pointer_targets_per_epoch": sum(r["pointers"] for r in train),
        }
        (a.output / "smoke-selection.json").write_text(json.dumps(index, indent=2))
    print(
        json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
