#!/usr/bin/env python3
"""Freeze nested Train500K Actions using certified indexes and metadata only.

No geometry replay/certification, model loading, GPU use, or Test target reads.
Metadata is cached incrementally; reruns are idempotent and refuse to replace
frozen manifests. Run with the existing PointerCAD Python (pyarrow available).
"""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = Path("/mnt/afs/L202500475/experiment")
EXPERIMENT = EXPERIMENTS / "pointer-v06-bplus-train500k-actions-20261026"
TRAIN8K = EXPERIMENTS / "pointer-v06-b4-train8k-20261025/data/selection.json"
INDEX = EXPERIMENTS / "zero2cad-stageone-20261024/job-A-bplus-v06/index.jsonl"
ARROW = Path("/mnt/afs/L202500475/outputs/data/sources/huggingface/Zero-To-CAD-100k")
SEED = "pointer-v06-train500k-actions-20261026-proportional-strata-v1"
VERSION = "train500k-metadata-v2"
FAMILIES = ["revolve", "sweep", "loft", "shell", "fillet", "chamfer", "boolean"]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_frozen(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"frozen artifact differs: {path}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def rank(key, seed=SEED):
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def physical(sample_key):
    dataset, revision, kind, split, row, uuid = sample_key.split("__")
    assert kind == "arrow-row" and split == "train"
    return dict(
        dataset=dataset.replace("-", "/", 1),
        revision=revision,
        kind=kind,
        split=split,
        row_index=int(row),
        uuid=uuid,
    )


def source_metadata(out):
    path = out / "source-metadata.json"
    if path.exists():
        return load(path)
    import pyarrow as pa

    result = {
        "schema": "zero2cad-lightweight-sources-v1",
        "splits": {},
        "references": {},
    }
    for split in ("train", "validation", "test"):
        state = ARROW / split / "state.json"
        info = ARROW / split / "dataset_info.json"
        files = load(state)["_data_files"]
        rows = []
        for item in files:
            with pa.memory_map(str(ARROW / split / item["filename"]), "r") as mapped:
                for batch in pa.ipc.open_stream(mapped):
                    # Test and Validation: identities only, never targets or content.
                    fields = (
                        ["uuid", "num_faces", "cadquery_ops_json"]
                        if split == "train"
                        else ["uuid"]
                    )
                    for row in batch.select(fields).to_pylist():
                        row["source_id"] = len(rows)
                        row["original_split"] = split
                        if split == "train":
                            raw = row.pop("cadquery_ops_json")
                            operations = json.loads(raw) if raw else []
                            row["source_operations_missing"] = not bool(raw)
                            names = {
                                str(op.get("op_name", "")).lower() for op in operations
                            }
                            row["source_operation_families"] = [
                                f
                                for f in FAMILIES
                                if f in names
                                or (
                                    f == "boolean"
                                    and bool(names & {"cut", "union", "intersect"})
                                )
                            ]
                        rows.append(row)
        assert len(rows) == load(info)["splits"][split]["num_examples"]
        result["splits"][split] = rows
        result["references"][split] = {
            "root": str(ARROW / split),
            "state_sha256": sha(state),
            "dataset_info_sha256": sha(info),
            "fingerprint": load(state)["_fingerprint"],
            "rows": len(rows),
            "arrow_files": [x["filename"] for x in files],
        }
        print(
            json.dumps(
                {"phase": "source_identities", "split": split, "rows": len(rows)}
            ),
            flush=True,
        )
    write_frozen(path, result)
    return result


def stratified_rank(rows, seed):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["stratum"]].append(row)
    ordered = []
    for key, group in sorted(buckets.items()):
        group.sort(key=lambda row: (rank(row["sample_key"], seed), row["sample_key"]))
        for i, row in enumerate(group):
            ordered.append(
                (
                    Fraction(2 * i + 1, 2 * len(group)),
                    rank(row["sample_key"], seed),
                    row,
                )
            )
    ordered.sort(key=lambda x: (x[0], x[1], x[2]["sample_key"]))
    return [x[2] for x in ordered]


def summarize(values):
    values = sorted(values)
    return {
        "count": len(values),
        "min": values[0],
        "median": statistics.median(values),
        "p90": values[math.ceil(0.9 * len(values)) - 1],
        "p99": values[math.ceil(0.99 * len(values)) - 1],
        "max": values[-1],
        "mean": round(statistics.mean(values), 4),
    }


def inspect_record(task):
    row, old = task
    payload = Path(row["artifact"]["path"]).read_bytes()
    overlay = json.loads(payload)
    sup = overlay["supervision"]
    ev = overlay["evidence"]
    identity = row["identity"]
    command = sup["command"]
    assert ev["anchor"]["identity"] == identity
    assert (
        len(command["action_boundaries"]) == row["actions"]
        and len(sup["pointer_targets"]) == row["pointers"]
    )
    assert (
        len({x["action_index"] for x in command["action_boundaries"]}) == row["actions"]
    )
    native_path = (
        Path(row["sample_dir"]) / "variants/000-v000/geometry/native/record.json"
    )
    # Published small record metadata only. Never open pack, images, or geometry.
    native = load(native_path)
    assert native["identity"] == identity and native["admission"]["status"] == "PASS"
    pack_hash = dict(ev["anchor"]["files"])["record.pack"]
    assert native["record_pack_sha256"] == pack_hash
    crs_hash = next(x["sha256"] for x in ev["source_artifacts"] if x["role"] == "crs")
    record = (
        old
        if old is not None
        else dict(
            identity=identity,
            sample_key=row["sample_key"],
            physical_source=row["physical_source"],
            group_id=Path(row["sample_dir"]).parents[2].name,
            variant_key="000-v000",
            overlay=str(Path(row["artifact"]["path"]).relative_to(EXPERIMENTS)),
            native_record=str(native_path),
            record_pack_sha256=pack_hash,
            crs_sha256=crs_hash,
            execution_id=ev["execution_id"],
            image_source="canonical_render",
            image_manifest=str(
                Path(row["sample_dir"]) / "modalities/images/manifest.json"
            ),
            actions=row["actions"],
            pointers=row["pointers"],
            command_atoms=len(command["tokens"]),
        )
    )
    assert (
        record["crs_sha256"] == crs_hash and record["record_pack_sha256"] == pack_hash
    )
    boundaries = command["action_boundaries"]
    operations = command["operations"]
    banks = sup["candidate_banks"]
    action_meta = []
    for boundary, op in zip(boundaries, operations):
        a = boundary["action_index"]
        targets = [t for t in sup["pointer_targets"] if t["action_index"] == a]
        state = next(s for s in native["steps"] if s["action_index"] == a)
        action_meta.append(
            {
                "action": a,
                "operation": op,
                "atoms": boundary["end"] - boundary["start"],
                "pointer_kinds": sorted({t["kind"] for t in targets}),
                "owner_head": any(t["kind"] == "EDGE" for t in targets),
                "native_entities": state["face_rows"]
                + state["edge_rows"]
                + state["loose_edge_rows"],
            }
        )
    return {
        "schema": VERSION,
        "sample_key": row["sample_key"],
        "record": record,
        "overlay_sha256": hashlib.sha256(payload).hexdigest(),
        "overlay_bytes": len(payload),
        "actions": row["actions"],
        "pointer_count": row["pointers"],
        "grammar_count": len(sup["grammar_targets"]),
        "grammar_labels": dict(Counter(t["label"] for t in sup["grammar_targets"])),
        "pointer_kinds": dict(Counter(t["kind"] for t in sup["pointer_targets"])),
        "operations": dict(Counter(operations)),
        "command_atoms": len(command["tokens"]),
        "action_atoms": [a["atoms"] for a in action_meta],
        "sketch_atoms": [a["atoms"] for a in action_meta if a["operation"] == "Sketch"],
        "native_entities": [a["native_entities"] for a in action_meta],
        "native_pack_bytes": native["record_pack_bytes"],
        "candidate_bank_sizes": [len(b["candidates"]) for b in banks],
        "max_body_bank": max(
            (len(b["candidates"]) for b in banks if b["kind"] == "BODY"), default=0
        ),
        "result_bodies": len(sup["result_bodies"]),
        "action_metadata": action_meta,
    }


def cached_metadata(tasks, out, workers):
    cache = out / "selected-metadata.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item = json.loads(line)
            assert item["schema"] == VERSION
            done[item["sample_key"]] = item
    pending = [t for t in tasks if t[0]["sample_key"] not in done]
    print(
        json.dumps(
            {"phase": "selected_metadata", "cached": len(done), "pending": len(pending)}
        ),
        flush=True,
    )
    # Windows keep task submission/output memory bounded on long records.
    with (
        cache.open("a", buffering=1) as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for start in range(0, len(pending), 256):
            for item in pool.map(
                inspect_record, pending[start : start + 256], chunksize=4
            ):
                f.write(json.dumps(item, sort_keys=True) + "\n")
                done[item["sample_key"]] = item
            print(
                json.dumps(
                    {
                        "phase": "selected_metadata",
                        "completed": min(start + 256, len(pending)),
                        "pending_total": len(pending),
                    }
                ),
                flush=True,
            )
    return done


def aggregate(rows):
    def counts(field):
        out = Counter()
        for row in rows:
            out.update(row[field])
        return dict(sorted(out.items()))

    return {
        "records": len(rows),
        "unique_actions": sum(r["actions"] for r in rows),
        "grammar_targets": sum(r["grammar_count"] for r in rows),
        "pointer_targets": sum(r["pointer_count"] for r in rows),
        "grammar_label_counts": counts("grammar_labels"),
        "pointer_kind_counts": counts("pointer_kinds"),
        "operation_action_counts": counts("operations"),
        "operation_record_counts": dict(
            Counter(op for r in rows for op in r["operations"])
        ),
        "actions_per_record": summarize([r["actions"] for r in rows]),
        "command_atoms_per_record": summarize([r["command_atoms"] for r in rows]),
        "action_atoms": summarize([v for r in rows for v in r["action_atoms"]]),
        "sketch_action_atoms": summarize([v for r in rows for v in r["sketch_atoms"]]),
        "native_entities_per_action": summarize(
            [v for r in rows for v in r["native_entities"]]
        ),
        "native_pack_bytes_per_record": summarize(
            [r["native_pack_bytes"] for r in rows]
        ),
        "candidate_bank_sizes": summarize(
            [v for r in rows for v in r["candidate_bank_sizes"]]
        ),
        "records_with_bank_over_128": sum(
            max(r["candidate_bank_sizes"], default=0) > 128 for r in rows
        ),
        "records_with_multibody_history": sum(r["max_body_bank"] > 1 for r in rows),
        "records_with_multiple_final_bodies": sum(r["result_bodies"] > 1 for r in rows),
        "overlay_bytes_total": sum(r["overlay_bytes"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    out = EXPERIMENT / "data"
    out.mkdir(parents=True, exist_ok=True)
    baseline = load(TRAIN8K)
    assert len(baseline["records"]) == 8192 and baseline["actions_per_epoch"] == 178191
    sources = source_metadata(out)
    arrow = sources["splits"]
    by_uuid = {s: {x["uuid"] for x in rows} for s, rows in arrow.items()}
    image_index = Path(baseline["validation_records"][0]["image_index"])
    images = load(image_index)["entries"]
    legacy_by_id = {tuple(r["corpus_identity"]): r for r in images}
    e1_ids = {tuple(r["identity"]) for r in baseline["validation_records"]}
    legacy_sources = [
        {
            "identity": r["corpus_identity"],
            "original_split": r["upstream_split"],
            "source_id": r["upstream_row"],
            "uuid": arrow[r["upstream_split"]][r["upstream_row"]]["uuid"],
        }
        for r in images
    ]
    e1_source = [r for r in legacy_sources if tuple(r["identity"]) in e1_ids]
    assert len(e1_source) == 128
    frozen = [
        ROOT / "config/pointer_v05_scaleup/selection.json",
        *sorted((ROOT / "benchmarks").glob("pointer_v06*/manifest.json")),
        EXPERIMENTS
        / "pointer-v06-b4-train8k-20261025/evaluation/termination-probe-manifest.json",
    ]
    # All legacy indexed physical sources are conservatively reserved, including
    # frozen diagnostic/evaluation records. Historical alias strings are not UUIDs.
    legacy_uuids = {r["uuid"] for r in legacy_sources}
    blocked_uuids = by_uuid["validation"] | by_uuid["test"] | legacy_uuids
    nested = {r["sample_key"]: r for r in baseline["records"]}
    nested_ids = {tuple(r["identity"]) for r in nested.values()}
    rows = []
    exclusions = []
    for line in INDEX.open():
        item = json.loads(line)
        assert item["status"] == "ok" and item["split"] == "train"
        artifacts = [
            a
            for a in item["artifacts"]
            if a["variant_id"] == "000-v000"
            and a["supervision_version"] == "0.6-causal-generative"
        ]
        assert len(artifacts) == 1
        a = artifacts[0]
        phys = physical(item["sample_key"])
        meta = arrow["train"][phys["row_index"]]
        assert phys["uuid"] == meta["uuid"] and item["source_id"] == phys["row_index"]
        identity = [
            "zero2cad100k-train",
            f"sample-{phys['row_index']:05d}",
            "000",
            "v000",
        ]
        reason = (
            "official_heldout_or_legacy_source_uuid"
            if phys["uuid"] in blocked_uuids
            else "fixed_e1_legacy_alias_collision"
            if tuple(identity) in e1_ids
            else None
        )
        if reason:
            exclusions.append({"sample_key": item["sample_key"], "reason": reason})
            continue
        action_bin = next((v for v in [8, 16, 32, 64] if a["actions"] <= v), 65)
        families = meta["source_operation_families"]
        primary = next(
            (
                f
                for f in [
                    "loft",
                    "sweep",
                    "shell",
                    "revolve",
                    "fillet",
                    "chamfer",
                    "boolean",
                ]
                if f in families
            ),
            "other",
        )
        density = (
            "low"
            if a["pointers"] < a["actions"]
            else "mid"
            if a["pointers"] < 2 * a["actions"]
            else "high"
        )
        row = {
            **item,
            "artifact": a,
            "identity": identity,
            "physical_source": phys,
            "actions": a["actions"],
            "pointers": a["pointers"],
            "source_operation_families": families,
            "stratum": f"{action_bin}|{primary}|{density}",
        }
        rows.append(row)
    pool = {r["sample_key"]: r for r in rows}
    assert set(nested) <= set(pool)
    assert len(pool) == len(rows) and len(
        {r["physical_source"]["uuid"] for r in rows}
    ) == len(rows)
    remainder = [r for r in rows if r["sample_key"] not in nested]
    dev = stratified_rank(remainder, SEED + "|internal-dev")[:512]
    dev_keys = {r["sample_key"] for r in dev}
    ranked = stratified_rank(
        [r for r in remainder if r["sample_key"] not in dev_keys], SEED + "|train"
    )
    train = [pool[k] for k in nested]
    total = 178191
    for row in ranked:
        train.append(row)
        total += row["actions"]
        if total >= 500000:
            break
    assert total >= 500000 and total - train[-1]["actions"] < 500000

    def ids(rs):
        return {r["physical_source"]["uuid"] for r in rs}

    assert (
        not ids(train) & ids(dev)
        and not ids(train) & blocked_uuids
        and not ids(dev) & blocked_uuids
    )
    test_rows = [
        r
        for r in arrow["test"]
        if r["uuid"] not in legacy_uuids | by_uuid["train"] | by_uuid["validation"]
    ]
    # Freeze identities before any selected overlay summaries; reusable across runs.
    selection_plan = {
        "seed": SEED,
        "target_unique_actions": 500000,
        "train_records": len(train),
        "actions": total,
        "nested_train8k_records": 8192,
        "train_keys": [r["sample_key"] for r in train],
        "internal_dev_keys": [r["sample_key"] for r in dev],
        "test_final_source_rows": test_rows,
        "train8k_sha256": sha(TRAIN8K),
        "train_ready_index_sha256": sha(INDEX),
    }
    write_frozen(out / "selection-plan.json", selection_plan)
    print(
        json.dumps(
            {
                "phase": "selection_frozen",
                "records": len(train),
                "actions": total,
                "internal_dev_records": len(dev),
                "unexposed_test_records": len(test_rows),
            }
        ),
        flush=True,
    )
    meta = cached_metadata(
        [(r, nested.get(r["sample_key"])) for r in train + dev], out, args.workers
    )
    train_stats = aggregate([meta[r["sample_key"]] for r in train])
    dev_stats = aggregate([meta[r["sample_key"]] for r in dev])
    selection = {
        k: v
        for k, v in baseline.items()
        if k
        not in {
            "records",
            "validation_records",
            "selection_purpose",
            "source_train2k_selection",
            "selection_strategy",
            "distinct_train_records",
            "actions_per_epoch",
            "pointer_targets_per_epoch",
            "ranked_additional_records",
            "nested_train2k_records",
            "selection_seed",
            "source_stageone_config",
        }
    }
    selection.update(
        selection_purpose="full_train500k_actions",
        selection_seed=SEED,
        selection_strategy="nested Train8K; proportional Action/operation/pointer strata; SHA256 within stratum; whole records to >=500K Actions",
        source_train8k_selection=str(TRAIN8K),
        source_train8k_selection_sha256=sha(TRAIN8K),
        records=[meta[r["sample_key"]]["record"] for r in train],
        validation_records=baseline["validation_records"],
        development_records=[meta[r["sample_key"]]["record"] for r in dev],
        distinct_train_records=len(train),
        actions_per_epoch=total,
        pointer_targets_per_epoch=train_stats["pointer_targets"],
        nested_train8k_records=8192,
        ranked_additional_records=len(train) - 8192,
        development_label="Internal Dev (official Train sources)",
        split_policy_reference=str(out / "split-policy.json"),
    )
    assert selection["records"][:8192] == baseline["records"]
    write_frozen(out / "selection.json", selection)
    policy = {
        "source_group_key": "dataset + UUID; all variants of one UUID stay in one role; only 000-v000 selected",
        "latent_design_groups": "No stable parent-design/family identifier exists in indexed source metadata. UUID isolation is certified; cross-UUID geometric similarity is not audited.",
        "storage_group_id": "legacy group_id is a delivery shard, NOT a design group",
        "official_split_references": sources["references"],
        "train_ready_index": str(INDEX),
        "train_ready_index_sha256": sha(INDEX),
        "train_ready_rows": 69793,
        "eligible_rows": len(rows),
        "exclusions": exclusions,
        "legacy_image_index": str(image_index),
        "legacy_image_index_sha256": sha(image_index),
        "legacy_indexed_sources_reserved": len(legacy_sources),
        "legacy_sources": legacy_sources,
        "reviewed_frozen_manifests": [
            {"path": str(f), "sha256": sha(f)} for f in frozen
        ],
        "fixed_e1_source_records": e1_source,
        "e1_exception": "Historical E1 is official Test-derived, despite its train-like alias. Preserve it for mandated comparisons. It is not a pristine Test evaluation.",
        "final_test_policy": "Reserve official Test UUIDs outside all 9,087 legacy indexed sources and all Train/Validation UUIDs. Never tune on this separate final reserve.",
        "official_test_exclusivity_limitation": "It is impossible to preserve historical Test-derived E1 monitoring and claim all official Test records have never been used in development.",
        "internal_dev_policy": "512 source-disjoint official Train Ready records chosen before extra training records; excludes all Train8K and heldout source UUIDs",
        "official_validation_status": "Source split available; no certified B+ v0.6/Native/image evaluation manifest published in stageone; use Internal Dev",
        "cross_split_uuid_overlaps": {
            f"{a}_{b}": len(by_uuid[a] & by_uuid[b])
            for a, b in [
                ("train", "validation"),
                ("train", "test"),
                ("validation", "test"),
            ]
        },
    }
    write_frozen(out / "split-policy.json", policy)
    summary = {
        "training": train_stats,
        "internal_dev": dev_stats,
        "fixed_e1_records": 128,
        "nested_train8k_records": 8192,
        "additional_training_records": len(train) - 8192,
        "updates_per_epoch": math.ceil(total / 16),
        "expected_optimizer_updates": 2 * math.ceil(total / 16),
        "last_global_block_actions": total % 16 or 16,
        "global_actions_per_update": 16,
        "source_pool_records": len(rows),
        "excluded_records": exclusions,
        "strata_eligible": dict(Counter(r["stratum"] for r in rows)),
        "strata_selected": dict(Counter(r["stratum"] for r in train)),
        "source_operation_record_counts_eligible": dict(
            Counter(f for r in rows for f in r["source_operation_families"])
        ),
        "source_operation_record_counts_selected": dict(
            Counter(f for r in train for f in r["source_operation_families"])
        ),
        "train8k_rows_bytewise_equivalent": True,
        "official_test_final_reserve_records": len(test_rows),
    }
    write_frozen(out / "selection-summary.json", summary)
    write_frozen(
        out / "internal-dev-reference.json",
        {
            "label": "Internal Dev, NOT official Validation",
            "records": selection["development_records"],
            "source_split": "train",
            "selection": str(out / "selection.json"),
            "record_count": 512,
            "periodic_record_count": 128,
            "periodic_identities": [
                r["identity"] for r in selection["development_records"][:128]
            ],
        },
    )
    write_frozen(
        out / "fixed-e1-reference.json",
        {
            "records": baseline["validation_records"],
            "source_records": e1_source,
            "source_selection": str(TRAIN8K),
            "source_selection_sha256": sha(TRAIN8K),
            "metric_definition": "existing owner.fixed_examples + owner.evaluate(bn_batch_stats=True); 254 Actions; unchanged",
        },
    )
    write_frozen(
        out / "official-validation-reference.json",
        {
            "label": "official Zero2CAD Validation",
            "records": arrow["validation"],
            "source": sources["references"]["validation"],
            "certified_assets_ready": False,
        },
    )
    write_frozen(
        out / "test-reference.json",
        {
            "label": "official Test final reserve (legacy indexed sources excluded)",
            "official_split": "test",
            "records": test_rows,
            "source": sources["references"]["test"],
            "full_official_test_records": arrow["test"],
            "legacy_excluded_source_ids": [
                r["source_id"] for r in legacy_sources if r["original_split"] == "test"
            ],
            "asset_binding_status": "pending Job C; bind only after checkpoint choice is frozen; no target-dependent filtering",
            "job_c_root": str(EXPERIMENTS / "zero2cad-stageone-20261024/job-C-test"),
            "training_selection_sha256": sha(out / "selection.json"),
        },
    )
    artifacts = [
        "source-metadata.json",
        "selection-plan.json",
        "selection.json",
        "split-policy.json",
        "selection-summary.json",
        "internal-dev-reference.json",
        "fixed-e1-reference.json",
        "official-validation-reference.json",
        "test-reference.json",
    ]
    write_frozen(
        out / "artifact-hashes.json", {name: sha(out / name) for name in artifacts}
    )
    print(
        json.dumps(
            {
                "phase": "complete",
                "records": len(train),
                "actions": total,
                "updates": summary["expected_optimizer_updates"],
                "grammar": train_stats["grammar_targets"],
                "pointers": train_stats["pointer_targets"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
