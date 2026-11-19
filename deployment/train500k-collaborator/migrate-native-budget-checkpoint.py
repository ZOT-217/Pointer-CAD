#!/usr/bin/env python3
"""Copy a Balanced500K checkpoint with only the Native decoder source hash updated."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


TARGET = "models/crs_pointercad/brep_bridge.py"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-bridge-sha256", required=True)
    parser.add_argument("--expected-step", type=int, default=2250)
    parser.add_argument("--expected-cursor", type=int, default=36000)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {args.output}")
    selection_digest = sha(args.selection)
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    metadata = saved.get("metadata", {})
    sources = metadata.get("source_sha256", {})
    if metadata.get("index_sha256") != selection_digest:
        raise SystemExit(
            "checkpoint selection hash does not match the relocated Balanced500K selection"
        )
    if (
        saved.get("global_step") != args.expected_step
        or saved.get("cursor") != args.expected_cursor
    ):
        raise SystemExit(
            "checkpoint step/cursor differs from the explicitly approved recovery point"
        )
    if sources.get(TARGET) != args.old_bridge_sha256:
        raise SystemExit(
            "checkpoint Native bridge hash differs from the expected pre-fix source"
        )
    current = {}
    for relative, expected in sources.items():
        current[relative] = sha(args.source_root / relative)
        if relative != TARGET and current[relative] != expected:
            raise SystemExit(f"unexpected training source drift: {relative}")
    if current[TARGET] == args.old_bridge_sha256:
        raise SystemExit("Native bridge has not changed")

    args.output.mkdir(parents=True, exist_ok=True)
    migrated = dict(saved)
    migrated_metadata = dict(metadata)
    migrated_sources = dict(sources)
    migrated_sources[TARGET] = current[TARGET]
    migrated_metadata["source_sha256"] = migrated_sources
    migrated["metadata"] = migrated_metadata
    destination = args.output / args.checkpoint.name
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(migrated, temporary)
    temporary.replace(destination)
    receipt = {
        "source_checkpoint": str(args.checkpoint),
        "migrated_checkpoint": str(destination),
        "selection_sha256": selection_digest,
        "global_step": saved["global_step"],
        "cursor": saved["cursor"],
        "updated_source": TARGET,
        "old_source_sha256": args.old_bridge_sha256,
        "new_source_sha256": current[TARGET],
        "other_sources_unchanged": True,
    }
    (args.output / "checkpoint-migration.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
