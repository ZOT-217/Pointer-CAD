#!/usr/bin/env python3
"""Minimal CPU-only frozen-manifest/launch validation; never load model or geometry."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from scripts.prepare_pointer_v06_train500k_actions import (
    EXPERIMENT,
    ROOT,
    TRAIN8K,
    load,
    sha,
    write_frozen,
)


def check(launch_only=False):
    config = load(ROOT / "config/pointer_v06_train500k_actions.json")
    path = Path(config["selection"])
    s = load(path)
    assert sha(path) == config["selection_sha256"]
    assert s["selection_purpose"] == "full_train500k_actions"
    assert len(s["records"]) == config["training_records"]
    actions = sum(r["actions"] for r in s["records"])
    assert actions == config["actions_per_epoch"] and actions >= 500000
    assert 2 * math.ceil(actions / 16) == config["expected_optimizer_updates"] == 62502
    assert (
        config["global_actions_per_update"] == 16
        and config["world_size"] == 4
        and config["batch_actions"] == 2
    )
    assert (
        config["epochs"] == 2
        and config["learning_rate"] == 1e-4
        and config["checkpoint_every"] == 750
    )
    assert config["scheduler_T_max"] == config["expected_optimizer_updates"]
    assert sum(r["pointers"] for r in s["records"]) == s["pointer_targets_per_epoch"]
    assert len(s["validation_records"]) == 128 and len(s["development_records"]) == 512
    assert str(EXPERIMENT) in config["output"] and "train8k" not in config["output"]
    result = {
        "schema": "train500k-minimal-validation-v1",
        "records": len(s["records"]),
        "unique_actions": actions,
        "optimizer_updates": config["expected_optimizer_updates"],
        "partial_final_block_actions": actions % 16,
        "nccl_executed": False,
        "gpu_training_executed": False,
        "launch_configuration_valid": True,
    }
    if launch_only:
        return result
    old = load(TRAIN8K)
    assert (
        s["records"][:8192] == old["records"]
        and s["validation_records"] == old["validation_records"]
    )
    assert s["fit_record_identities"] == old["fit_record_identities"]
    sources = load(EXPERIMENT / "data/source-metadata.json")["splits"]
    source_sets = {role: {r["uuid"] for r in rows} for role, rows in sources.items()}
    roles = {
        name: {r["physical_source"]["uuid"] for r in s[field]}
        for name, field in [("train", "records"), ("dev", "development_records")]
    }
    for name, field in [("train", "records"), ("dev", "development_records")]:
        rows = s[field]
        assert len(roles[name]) == len(rows)
        assert all(r["physical_source"]["split"] == "train" for r in rows)
        assert roles[name] <= source_sets["train"]
        assert (
            not roles[name] & source_sets["validation"]
            and not roles[name] & source_sets["test"]
        )
        assert len({tuple(r["identity"]) for r in rows}) == len(rows)
    assert not roles["train"] & roles["dev"]
    test = load(EXPERIMENT / "data/test-reference.json")
    test_uuids = {r["uuid"] for r in test["records"]}
    assert len(test_uuids) == len(test["records"]) == 645
    policy = load(EXPERIMENT / "data/split-policy.json")
    legacy = {r["uuid"] for r in policy["legacy_sources"]}
    assert test_uuids <= source_sets["test"] and not test_uuids & (
        legacy | source_sets["train"] | source_sets["validation"]
    )
    assert all(r["original_split"] == "test" for r in policy["fixed_e1_source_records"])
    workload = load(EXPERIMENT / "data/nccl-smoke-workload.json")
    assert (
        len(workload)
        == len({(tuple(a["identity"]), a["action"]) for a in workload})
        == 19
    )
    per_rank = [set() for _ in range(4)]
    for offset, block in [(0, workload[:16]), (1, workload[16:])]:
        for i, a in enumerate(block):
            per_rank[(offset + i) % 4].update(a["pointer_kinds"])
    assert "EDGE" in per_rank[0] and all("EDGE" not in k for k in per_rank[1:])
    assert len({tuple(sorted(k)) for k in per_rank}) > 1
    assert sha(EXPERIMENT / "evaluation/termination-probe-manifest.json") == sha(
        TRAIN8K.parents[1] / "evaluation/termination-probe-manifest.json"
    )
    for name, expected in config["artifact_hashes"].items():
        assert sha(EXPERIMENT / name) == expected, name
    for name, expected in config["evaluation_manifest_hashes"].items():
        assert sha(EXPERIMENT / "evaluation" / name) == expected, name
    result.update(
        train8k_overlap_records=8192,
        internal_dev_records=512,
        fixed_e1_records=128,
        all_frozen_hashes_match=True,
        source_group_overlaps=0,
        final_test_reserve_records=645,
        e1_official_test_provenance_disclosed=True,
        smoke_actions=19,
        smoke_pointer_heads_by_rank=[sorted(k) for k in per_rank],
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch-only", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    result = check(args.launch_only)
    if args.report:
        write_frozen(args.report, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
