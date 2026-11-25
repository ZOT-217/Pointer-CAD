"""One metadata-only pass: freeze baseline, count clouds, retain all membership."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from cadquery_baseline.data.programs import key, write_json
from cadquery_baseline.data.geometry_asset_locators import supplement_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument(
        "--publication-release",
        type=Path,
        help="Publication marker root when indexes are locally mirrored",
    )
    ap.add_argument("--supplement", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads(args.baseline.read_text())
    config = {
        **baseline,
        "model": args.model,
        "release": str(args.publication_release or args.release),
    }
    pc = {
        "enabled": True,
        "kind": "surface",
        "missing": "image_only",
        "tokens": 128,
        "min_tokens": 1,
        "reduction": "deterministic_fps_voronoi",
        "accounting_token_id": 0,
        "feature_dim": 972,
        "grid_size_m": 0.001,
        "frame": "CAD_WORLD_M",
        "center": False,
        "scale": 1.0,
        "encoder_package": "point-transformer-v3==0.1.2",
        "encoder_repo": "Pointcept/Utonia",
        "encoder_revision": "9457f025e36c7001ee962a542f0d27a5b600e1e7",
        "weights": args.weights,
        "weights_sha256": "3d7afb731771556ebdf20abd1b6a1f022d9b9f105db8446f5eff02037f7fceb9",
        "supplement": str(args.supplement),
        "supplement_sha256": hashlib.sha256(args.supplement.read_bytes()).hexdigest(),
    }
    config["pointcloud"] = pc
    counts, samples, hashes = {}, {}, {}
    with (args.output / "missing_surface.jsonl").open("w") as missing:
        for split in ("train", "val", "test"):
            path = args.release / "indexes" / f"{split}_records.jsonl"
            config[split + "_index"] = str(path)
            digest = hashlib.sha256()
            cohorts = {"with_point": [], "without_point": []}
            with path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    original = json.loads(line)
                    row = supplement_record(original, args.supplement)
                    group = f"{row['source']}/{split}"
                    count = counts.setdefault(group, Counter())
                    count["records"] += 1
                    present = bool(row["assets"].get("pointcloud_surface"))
                    count["canonical_surface"] += bool(
                        original["assets"].get("pointcloud_surface")
                    )
                    count["surface"] += present
                    count["missing"] += not present
                    cohorts["with_point" if present else "without_point"].append(
                        key(row)
                    )
                    if present and group not in samples:
                        samples[group] = row
                    if not present:
                        missing.write(
                            json.dumps(
                                {
                                    "key": key(row),
                                    "source": row["source"],
                                    "split": split,
                                    "handling": "image_only_no_point_slots",
                                }
                            )
                            + "\n"
                        )
            hashes[split] = digest.hexdigest()
            if hashes[split] != baseline["release_receipt"][split]["sha256"]:
                raise ValueError(f"{split} index differs from completed baseline")
            # Same explicit keys serve both image-only and Image+PC evaluation.
            if split != "train":
                for kind, keys in cohorts.items():
                    write_json(args.output / f"{split}_{kind}_keys.json", keys)
    write_json(
        args.output / "coverage.json",
        {
            "counts": counts,
            "baseline_index_sha256": hashes,
            "payloads_opened_in_count_pass": 0,
            "membership_changed": False,
        },
    )
    write_json(args.output / "representative_records.json", list(samples.values()))
    write_json(args.output / "config.json", config)
    print(json.dumps({"counts": counts, "config": str(args.output / "config.json")}))


if __name__ == "__main__":
    main()
