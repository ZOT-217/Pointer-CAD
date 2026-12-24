"""Bind ACP config to the final Data Session release without changing its indexes."""

import argparse
import json
from pathlib import Path
from cadquery_baseline.data.records import iter_records, record_key
from cadquery_baseline.run_io import file_sha256, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--membership", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()
    if not (args.release / "complete.json").is_file():
        raise ValueError("Published release complete.json required")
    receipt = {}
    for split, count in [("train", 41285), ("val", 768), ("test", 1536)]:
        index = args.release / "indexes" / f"{split}_records.jsonl"
        rows = list(iter_records(index))
        original = [
            json.loads(line)
            for line in (args.membership / f"{split}_membership.jsonl")
            .read_text()
            .splitlines()
        ]
        if len(rows) != count or {record_key(r) for r in rows} != {
            record_key(r) for r in original
        }:
            raise ValueError(f"{split} membership changed")
        for r in rows:
            if r.get("publication_status") == "v3_staged_not_published":
                raise ValueError("Still using staged records")
            # No local staging paths may reach ACP; existing mounted AOSS paths are retained.
            refs = [r["assets"]["cadquery"], *r["assets"]["rgb"]]
            if any("outputs/data/releases/mixed500k-v3/" in str(ref) for ref in refs):
                raise ValueError("Staged input locator remains")
        receipt[split] = {
            "path": str(index),
            "records": count,
            "sha256": file_sha256(index),
        }
    config = json.loads(args.template.read_text())
    config.update(
        {
            "release": str(args.release),
            "train_index": receipt["train"]["path"],
            "val_index": receipt["val"]["path"],
            "test_index": receipt["test"]["path"],
            "release_receipt": receipt,
        }
    )
    if args.model:
        config["model"] = str(args.model)
    write_json(args.output, config)


if __name__ == "__main__":
    main()
