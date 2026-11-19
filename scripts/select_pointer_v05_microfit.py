#!/usr/bin/env python3
"""Choose short, feature-unique certified actions for the B4 micro-fit gate."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pointer_v05_scaleup_common import ROOT, ShardedCorpus, validate_index
from scripts.train_pointer_v05_scaleup import feature_peers


def main():
    index = validate_index()
    train = {
        tuple(row["identity"]) for row in index["records"] if row["split"] == "train"
    }
    if len(train) < 3:
        raise RuntimeError("fewer than three pilot records are available for Gate 1")
    corpus = ShardedCorpus(
        index, train, ROOT / "outputs/pointer-v05-scaleup-micro-selection"
    )
    candidates = []
    for key in sorted(train):
        supervision = corpus.records[key].supervision
        operations = supervision["command"]["operations"]
        boundaries = supervision["command"]["action_boundaries"]
        for boundary in boundaries:
            action = boundary["action_index"]
            sources = [
                row
                for row in supervision["pointer_targets"]
                if row["action_index"] == action
            ]
            if not 1 <= len(sources) <= 3 or boundary["end"] - boundary["start"] > 900:
                continue
            if any(
                len(supervision["candidate_banks"][row["candidate_bank"]]["candidates"])
                <= 1
                or len(
                    supervision["candidate_banks"][row["candidate_bank"]]["candidates"]
                )
                > 128
                for row in sources
            ):
                continue
            edge = [row for row in sources if row["kind"] == "EDGE"]
            if (
                operations[action] in {"FilletFeature", "ChamferFeature"}
                and len(edge) != 1
            ):
                continue
            if any(row["kind"] == "EDGE" for row in sources) and operations[
                action
            ] not in {"FilletFeature", "ChamferFeature"}:
                continue
            kinds = {row["kind"] for row in sources}
            category = (
                "fillet_edge"
                if operations[action] == "FilletFeature" and edge
                else "chamfer_edge"
                if operations[action] == "ChamferFeature" and edge
                else "body_profile"
                if kinds & {"BODY", "PROFILE"}
                else None
            )
            if category is None:
                continue
            if edge:
                state, brep = corpus.state_for(key, action)
                if any(feature_peers(row, supervision, brep) for row in sources):
                    del state, brep
                    continue
            banks = [
                len(supervision["candidate_banks"][row["candidate_bank"]]["candidates"])
                for row in sources
            ]
            target_rows = [
                {
                    "kind": row["kind"],
                    "field": row["field"],
                    "target_index": row["target_index"],
                    "bank_size": size,
                    "target_candidate": row["target_candidate"],
                }
                for row, size in zip(sources, banks)
            ]
            candidates.append(
                {
                    "identity": key,
                    "action_index": action,
                    "operation": operations[action],
                    "category": category,
                    "pointer_targets": target_rows,
                    "action_atoms": boundary["end"] - boundary["start"],
                    "candidate_bank_sizes": banks,
                }
            )
            if edge:
                del state, brep
    corpus.close()
    available_by_category = Counter(row["category"] for row in candidates)
    quotas = {
        category: min(quota, available_by_category[category])
        for category, quota in (
            ("fillet_edge", 5),
            ("chamfer_edge", 5),
            ("body_profile", 4),
        )
    }
    if (
        quotas["fillet_edge"] < 2
        or quotas["chamfer_edge"] < 2
        or quotas["body_profile"] < 2
    ):
        raise ValueError(
            f"training subset lacks required Gate 1 mix: {dict(available_by_category)}"
        )
    selected = []
    used_records = Counter()
    for category, quota in quotas.items():
        pool = [row for row in candidates if row["category"] == category]
        if len(pool) < quota:
            raise ValueError(
                f"insufficient unique {category} actions: {len(pool)}/{quota}"
            )
        for _ in range(quota):
            row = min(
                pool,
                key=lambda r: (
                    used_records[tuple(r["identity"])],
                    r["action_atoms"],
                    hashlib.sha256(
                        f"{r['identity']}:{r['action_index']}".encode()
                    ).hexdigest(),
                ),
            )
            selected.append(row)
            used_records[tuple(row["identity"])] += 1
            pool.remove(row)
    for row in sorted(
        (
            r
            for r in candidates
            if r["category"] == "body_profile" and r not in selected
        ),
        key=lambda r: (r["action_atoms"], r["identity"], r["action_index"]),
    ):
        if sum(len(item["pointer_targets"]) for item in selected) >= 20:
            break
        if (
            sum(len(item["pointer_targets"]) for item in selected)
            + len(row["pointer_targets"])
            > 32
        ):
            continue
        selected.append(row)
        used_records[tuple(row["identity"])] += 1

    def bucket(size):
        return "2-8" if size <= 8 else "9-32" if size <= 32 else "33-128"

    represented = {
        bucket(size) for row in selected for size in row["candidate_bank_sizes"]
    }
    for needed in sorted({"2-8", "9-32", "33-128"} - represented):
        pool = [
            row
            for row in candidates
            if row not in selected
            and needed in {bucket(size) for size in row["candidate_bank_sizes"]}
        ]
        if not pool:
            raise ValueError(f"micro-fit lacks candidate bank bucket {needed}")
        row = min(
            pool, key=lambda r: (r["action_atoms"], r["identity"], r["action_index"])
        )
        if (
            sum(len(item["pointer_targets"]) for item in selected)
            + len(row["pointer_targets"])
            > 32
        ):
            raise ValueError("micro-fit bank diversity exceeds 32 Pointer targets")
        selected.append(row)
        used_records[tuple(row["identity"])] += 1
    if len({tuple(row["identity"]) for row in selected}) < 3:
        raise ValueError("micro-fit needs several CAD records")
    target_count = sum(len(row["pointer_targets"]) for row in selected)
    if not 16 <= target_count <= 32:
        raise ValueError(f"micro-fit target count outside 16-32: {target_count}")
    selected.sort(key=lambda row: (row["identity"], row["action_index"]))
    output = ROOT / "config/pointer_v05_scaleup/microfit.json"
    output.write_text(
        json.dumps(
            {
                "schema": "pointer-v05-b4-clean-microfit-v1",
                "criteria": {
                    "max_action_atoms": 900,
                    "bank_size": [2, 128],
                    "finishing_edge_list_size": 1,
                    "exact_positive_feature_peers": 0,
                },
                "bank_size_buckets": sorted(
                    {
                        bucket(size)
                        for row in selected
                        for size in row["candidate_bank_sizes"]
                    }
                ),
                "records": len(used_records),
                "pointer_targets": target_count,
                "actions": selected,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "actions": len(selected),
                "records": len(used_records),
                "targets": target_count,
                "categories": dict(Counter(r["category"] for r in selected)),
            }
        )
    )


if __name__ == "__main__":
    main()
