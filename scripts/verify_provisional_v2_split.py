#!/usr/bin/env python3
"""Independent grouped-split leakage check across all frozen variants."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import ijson
from scripts.audit_provisional_native_v2 import (
    canonical_hash,
    geometry_signature,
    identity,
    digest,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--provisional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.provisional / "provisional_manifest.json").read_text())
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    if manifest["frozen_manifest_sha256"] != digest(args.corpus / "manifest.json"):
        raise ValueError("frozen corpus identity differs")
    accepted = {tuple(entry["identity"]) for entry in manifest["entries"]}
    train, validation = (
        {tuple(key) for key in split[part]} for part in ("train", "validation")
    )
    if train & validation or train | validation != accepted:
        raise ValueError("split does not partition accepted records")
    parent = list(range(9087))
    signatures = {}
    entries = []

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        parent[find(left)] = find(right)

    with (args.corpus / "manifest.json").open("rb") as stream:
        for index, entry in enumerate(
            ijson.items(stream, "entries.item", use_float=True)
        ):
            key = tuple(identity(entry))
            entries.append(key)
            provenance = entry.get("provenance", {})
            marks = (
                ("sample", entry["dataset"], entry["sample_id"]),
                ("source", provenance.get("source_sha256")),
                ("trajectory", canonical_hash(entry["trajectory"])),
                ("geometry", canonical_hash(geometry_signature(entry["trajectory"]))),
            )
            for mark in marks:
                if mark[-1] is None:
                    continue
                if mark in signatures:
                    union(index, signatures[mark])
                else:
                    signatures[mark] = index
    if len(entries) != len(parent):
        raise ValueError("frozen population changed")
    components = defaultdict(set)
    for index, key in enumerate(entries):
        if key in accepted:
            components[find(index)].add("train" if key in train else "validation")
    leaking = [root for root, labels in components.items() if len(labels) > 1]
    if leaking:
        raise ValueError(
            f"{len(leaking)} original/geometry groups cross held-out split"
        )
    sizes = Counter()
    for index, key in enumerate(entries):
        if key in accepted:
            sizes[find(index)] += 1
    result = {
        "status": "PASS",
        "frozen_records": len(entries),
        "accepted_records": len(accepted),
        "train_records": len(train),
        "validation_records": len(validation),
        "accepted_groups": len(components),
        "multi_variant_accepted_groups": sum(n > 1 for n in sizes.values()),
        "max_accepted_group_size": max(sizes.values()),
        "cross_split_groups": len(leaking),
        "split_sha256": digest(args.provisional / "split_manifest.json"),
        "manifest_sha256": digest(args.provisional / "provisional_manifest.json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
