#!/usr/bin/env python3
"""Bounded manifest and optional CPU consumer check; never initialize a model."""

import argparse
import json
import math
from pathlib import Path
from scripts.prepare_pointer_v06_zero_balanced import (
    ROOT,
    OLD,
    OUT,
    lines,
    read,
    digest,
    freeze,
)


def check():
    c = read(ROOT / "config/pointer_v06_zero_balanced.json")
    s = read(c["selection"])
    old = read(OLD / "data/selection.json")
    assert digest(c["selection"]) == c["selection_sha256"]
    rows = s["records"]
    n = sum(r["actions"] for r in rows)
    assert (
        500000 <= n <= 505000 and n == s["actions_per_epoch"] == c["actions_per_epoch"]
    )
    assert (
        len(rows) == c["training_records"] == len({tuple(r["identity"]) for r in rows})
    )
    assert (
        len(rows)
        == len({r["sample_key"] for r in rows})
        == len({r["physical_source"]["uuid"] for r in rows})
    )
    assert sum(r["pointers"] for r in rows) == s["pointer_targets_per_epoch"]
    assert (
        c["epochs"] == 2
        and c["global_actions_per_update"] == 16
        and c["batch_actions"] == 2
        and c["world_size"] == 4
    )
    assert c["updates_per_epoch"] == math.ceil(n / 16)
    assert (
        c["scheduler_T_max"] == c["expected_optimizer_updates"] == 2 * math.ceil(n / 16)
    )
    for key in ("validation_records", "development_records", "test_records"):
        assert s.get(key) == old.get(key), key
    assert len(s["validation_records"]) == 128 and len(s["development_records"]) == 512
    src = read(OLD / "data/source-metadata.json")["splits"]
    sets = {k: {r["uuid"] for r in v} for k, v in src.items()}
    uuids = {r["physical_source"]["uuid"] for r in rows}
    assert uuids <= sets["train"] and not uuids & (sets["validation"] | sets["test"])
    assert not uuids & {r["physical_source"]["uuid"] for r in s["development_records"]}
    excluded = {
        r["sample_key"] for r in read(OLD / "data/split-policy.json")["exclusions"]
    }
    assert not excluded & {r["sample_key"] for r in rows}
    workload = read(OUT / "data/nccl-smoke-workload.json")
    ids = {tuple(r["identity"]) for r in rows}
    assert (
        len(workload)
        == len({(tuple(a["identity"]), a["action"]) for a in workload})
        == 19
    )
    assert all(tuple(a["identity"]) in ids for a in workload)
    for name, h in c["artifact_hashes"].items():
        assert digest(OUT / name) == h, name
    for name, h in c["evaluation_manifest_hashes"].items():
        assert digest(OUT / "evaluation" / name) == h, name
    return dict(
        records=len(rows),
        unique_actions=n,
        updates_per_epoch=math.ceil(n / 16),
        total_updates=2 * math.ceil(n / 16),
        final_block_actions=n % 16 or 16,
        heldout_unchanged=True,
        source_uuid_overlaps=0,
        all_frozen_hashes_match=True,
        gpu_executed=False,
        training_executed=False,
    )


def cpu_sample():
    from transformers import AutoProcessor
    from models.crs_pointercad import Stage2QwenCollator
    from models.crs_pointercad.native_v06 import (
        load_v06_selection,
        CertifiedPointerV06Corpus,
    )
    from models.crs_pointercad.images import Stage2ImageManifest

    s = load_v06_selection(OUT / "data/selection.json")
    keys = {r["sample_key"] for r in s["records"]}
    candidates = [
        r for r in lines(OUT / "data/candidate-features.jsonl") if r["key"] in keys
    ]
    old_keys = {r["sample_key"] for r in read(OLD / "data/selection.json")["records"]}
    chosen = []
    for pred in (
        lambda r: r["key"] in old_keys,
        lambda r: r["key"] not in old_keys and "SweepFeature" in r["operations"],
        lambda r: r["key"] not in old_keys and "LoftFeature" in r["operations"],
        lambda r: "RESOLVED_GEOMETRY" in r["pointer_kinds"],
    ):
        chosen.append(
            min(
                (r for r in candidates if pred(r) and r not in chosen),
                key=lambda r: (r["max_action_atoms"], r["actions"], r["key"]),
            )
        )
    sample = {**s, "records": [r["record"] for r in chosen]}
    corpus = CertifiedPointerV06Corpus(sample, split="train")
    processor = AutoProcessor.from_pretrained(
        "/mnt/afs/L202500475/outputs/model/base/Qwen2.5-VL-3B-Instruct",
        local_files_only=True,
        use_fast=False,
    )
    first = next(iter(corpus.records.values())).supervision
    collator = Stage2QwenCollator(
        processor,
        grammar_vocabulary={
            label: i for i, label in enumerate(first["grammar_vocabulary"])
        },
    )
    results = []
    for r in chosen:
        row = r["record"]
        identity = tuple(row["identity"])
        paths = Stage2ImageManifest(row["image_manifest"]).paths_for(identity)
        assert len(paths) == 8
        pack = Path(row["native_record"]).parent / "record.pack"
        with pack.open("rb") as f:
            assert f.read(4)
        sequence = corpus.collate_record(identity, collator)
        assert len(sequence.action_boundaries) == r["actions"]
        assert len(sequence.pointer_positions) == sum(r["pointer_kinds"].values())
        assert sequence.image_grid_thw.shape[0] == 8
        # Read existing Native snapshots for all sampled pointer-bearing actions.
        actions = sorted(
            {
                t["action_index"]
                for t in corpus.records[identity].supervision["pointer_targets"]
            }
        )
        for action in actions:
            corpus.state_for(identity, action)
        results.append(
            dict(
                key=r["key"],
                actions=r["actions"],
                operations=r["operations"],
                pointer_kinds=r["pointer_kinds"],
                qwen_tokens=int(sequence.input_ids.numel()),
                canonical_views=len(paths),
                native_actions_checked=len(actions),
                pack_bytes=pack.stat().st_size,
                overlay=row["overlay"],
                native_record=row["native_record"],
                image_manifest=row["image_manifest"],
            )
        )
    corpus.close()
    return dict(
        cpu_collator_passed=True,
        model_loaded=False,
        gpu_executed=False,
        samples=results,
        scope="Four Zero2CAD records, including newly selected Sweep/Loft and RESOLVED_GEOMETRY. CadQuarry excluded per revised scope.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--launch-only", action="store_true")
    p.add_argument("--cpu-sample", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    result = check()
    if a.cpu_sample:
        result["consumer"] = cpu_sample()
    if a.report:
        freeze(a.report, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
