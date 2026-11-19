#!/usr/bin/env python3
"""Freeze coverage-balanced complete records; never regenerate certified assets.

Inventory reads each uncached certified overlay once, retaining only sampling
features. Existing inspected metadata is reused. Selection uses a deterministic
lazy greedy concave marginal objective, without geometry reads or execution.
"""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import heapq
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AFS = Path("/mnt/afs/L202500475")
OLD = AFS / "experiment/pointer-v06-bplus-train500k-actions-20261026"
OUT = AFS / "experiment/pointer-v06-bplus-train500k-zero-balanced-20261027"
ZERO_INDEX = AFS / "experiment/zero2cad-stageone-20261024/job-A-bplus-v06/index.jsonl"
SEED = "zero-balanced-20261027-v1"


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as f:
        for s in f:
            if s.strip():
                yield json.loads(s)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def freeze(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
    if p.exists():
        if p.read_bytes() != data:
            raise ValueError(f"frozen artifact differs: {p}")
    else:
        p.write_bytes(data)


def binof(n):
    return next((b for b in (8, 24, 64, 128) if n <= b), 129)


def rank(k):
    return hashlib.sha256(f"{SEED}|{k}".encode()).hexdigest()


def compact(meta, source="Zero2CAD", family=None):
    r = meta["record"]
    r = dict(r)
    if not Path(r["overlay"]).is_absolute():
        r["overlay"] = str(AFS / "experiment" / r["overlay"])
    return dict(
        key=r["sample_key"],
        source=source,
        family=family,
        record=r,
        actions=r["actions"],
        operations=meta["operations"],
        pointer_kinds=meta["pointer_kinds"],
        grammar_count=meta["grammar_count"],
        command_atoms=meta["command_atoms"],
        max_action_atoms=max(meta["action_atoms"], default=0),
        max_sketch_atoms=max(meta["sketch_atoms"], default=0),
        max_candidate_bank=max(meta["candidate_bank_sizes"], default=0),
        max_native_entities=max(meta["native_entities"], default=0),
        overlay_bytes=meta["overlay_bytes"],
        multi_entity_slots=None,
        multi_entity_note="not present in reused metadata; unknown, not zero",
    )


def inspect(task):
    item, source, family = task
    r = dict(item)
    payload = Path(r["overlay"]).read_bytes()
    o = json.loads(payload)
    s = o["supervision"]
    c = s["command"]
    e = o["evidence"]
    bs = c["action_boundaries"]
    ps = s["pointer_targets"]
    assert len(bs) == r["actions"] and len(ps) == r["pointers"]
    assert e["anchor"]["identity"] == r["identity"]
    r.update(
        record_pack_sha256=dict(e["anchor"]["files"])["record.pack"],
        crs_sha256=o["source_crs_sha256"],
        execution_id=e["execution_id"],
        command_atoms=len(c["tokens"]),
    )
    sizes = [b["end"] - b["start"] for b in bs]
    return dict(
        key=r["sample_key"],
        source=source,
        family=family,
        record=r,
        actions=r["actions"],
        operations=dict(Counter(c["operations"])),
        pointer_kinds=dict(Counter(t["kind"] for t in ps)),
        grammar_count=len(s["grammar_targets"]),
        command_atoms=len(c["tokens"]),
        max_action_atoms=max(sizes, default=0),
        max_sketch_atoms=max(
            (n for n, op in zip(sizes, c["operations"]) if op == "Sketch"), default=0
        ),
        max_candidate_bank=max(
            (len(b["candidates"]) for b in s["candidate_banks"]), default=0
        ),
        max_native_entities=None,
        overlay_bytes=len(payload),
        multi_entity_slots=None,
        multi_entity_note="not available in inventory; distinct token positions do not measure multi-entity selections",
    )


def inventory(workers):
    path = OUT / "data/candidate-features.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read(OLD / "data/selection.json")
    policy = read(OLD / "data/split-policy.json")
    blocked = {r["sample_key"] for r in policy["exclusions"]} | {
        r["sample_key"] for r in old["development_records"]
    }
    tasks = []
    cached = {}
    for m in lines(OLD / "data/selected-metadata.jsonl"):
        if m["sample_key"] not in blocked:
            cached[m["sample_key"]] = compact(m)
    zero = []
    for row in lines(ZERO_INDEX):
        k = row["sample_key"]
        if k in blocked:
            continue
        a = next(a for a in row["artifacts"] if a["variant_id"] == "000-v000")
        parts = k.split("__")
        index = int(parts[-2])
        uuid = parts[-1]
        r = dict(
            sample_key=k,
            identity=["zero2cad100k-train", f"sample-{index:05d}", "000", "v000"],
            physical_source={
                "dataset": "ADSKAILab/Zero-To-CAD-100k",
                "uuid": uuid,
                "split": "train",
                "row_index": index,
            },
            overlay=a["path"],
            native_record=str(
                Path(row["sample_dir"])
                / "variants/000-v000/geometry/native/record.json"
            ),
            image_source="canonical_render",
            image_manifest=str(
                Path(row["sample_dir"]) / "modalities/images/manifest.json"
            ),
            actions=a["actions"],
            pointers=a["pointers"],
        )
        zero.append(r)
    completed = {r["key"] for r in lines(path)} if path.exists() else set()
    with path.open("a") as f:
        for r in zero:
            k = r["sample_key"]
            if k in completed:
                continue
            if k in cached:
                f.write(json.dumps(cached[k], sort_keys=True) + "\n")
                completed.add(k)
            else:
                tasks.append((r, "Zero2CAD", None))
        f.flush()
        print(
            json.dumps(
                {
                    "phase": "inventory",
                    "reuse": len(completed),
                    "inspect_certified_overlays": len(tasks),
                }
            ),
            flush=True,
        )
        with ProcessPoolExecutor(workers) as pool:
            for i, result in enumerate(pool.map(inspect, tasks, chunksize=8)):
                f.write(json.dumps(result, sort_keys=True) + "\n")
                if i % 1000 == 0:
                    f.flush()
                    print(
                        json.dumps(
                            {
                                "phase": "overlay_features",
                                "done": i + 1,
                                "total": len(tasks),
                            }
                        ),
                        flush=True,
                    )
    rows = list(lines(path))
    assert len(rows) == len(zero) == len({r["key"] for r in rows})
    freeze(
        OUT / "data/source-discovery.json",
        dict(
            zero_eligible_records=len(zero),
            zero_eligible_actions=sum(r["actions"] for r in zero),
            zero_index=str(ZERO_INDEX),
            zero_index_sha256=digest(ZERO_INDEX),
            zero_split_policy=str(OLD / "data/split-policy.json"),
            internal_dev_excluded=512,
            limitation="Zero2CAD only per revised task. CadQuarry restoration/rendering is handled separately by user. No geometric design-family disjointness claim.",
        ),
    )
    return rows


def native_summary(row):
    """Only the small published record.json; never open CAD geometry or packs."""
    native = read(row["record"]["native_record"])
    assert (
        native["identity"] == row["record"]["identity"]
        and native["admission"]["status"] == "PASS"
    )
    assert native["record_pack_sha256"] == row["record"]["record_pack_sha256"]
    return dict(
        key=row["key"],
        max_native_entities=max(
            (
                s["face_rows"] + s["edge_rows"] + s["loose_edge_rows"]
                for s in native["steps"]
            ),
            default=0,
        ),
        native_pack_bytes=native["record_pack_bytes"],
    )


def features(r, op_totals, ptr_totals):
    n = r["actions"]
    out = {}
    for k, v in r["operations"].items():
        out["op:" + k] = v
    for k, v in r["pointer_kinds"].items():
        out["ptr:" + k] = v
    out["length:" + str(binof(n))] = n
    out["source:" + r["source"]] = n
    out[
        "profile:"
        + r["source"]
        + "|"
        + str(r.get("family"))
        + "|"
        + str(binof(n))
        + "|"
        + ",".join(sorted(r["operations"]))
        + "|"
        + ",".join(sorted(r["pointer_kinds"]))
    ] = 1
    for op in r["operations"]:
        if op_totals[op] < 0.02 * sum(op_totals.values()):
            out["joint:" + op + "|" + str(binof(n))] = 1
            for ptr in r["pointer_kinds"]:
                if ptr in ("FACE", "RESOLVED_GEOMETRY", "SKETCH_REFERENCE"):
                    out["joint:" + op + "|" + ptr] = 1
    if r["max_sketch_atoms"] > 128:
        out["complex_sketch"] = 1
    if r["max_candidate_bank"] > 128:
        out["large_bank"] = 1
    return out


def select(rows):
    ops = Counter()
    ptrs = Counter()
    for r in rows:
        ops.update(r["operations"])
        ptrs.update(r["pointer_kinds"])
    total = sum(r["actions"] for r in rows)
    fs = [features(r, ops, ptrs) for r in rows]
    available = Counter()
    for f in fs:
        available.update(f)
    weights = {}
    scales = {}
    for k, v in available.items():
        if k.startswith("op:"):
            # Rare families have high value even with few available Actions.
            weights[k] = (
                12
                if v < 0.005 * total
                else 7
                if v < 0.02 * total
                else 2.5
                if v < 0.06 * total
                else 1
            )
            scales[k] = max(10, min(v * 0.12, 15000))
        elif k.startswith("ptr:"):
            weights[k] = (
                5
                if k.endswith(("FACE", "RESOLVED_GEOMETRY"))
                else 2
                if k.endswith("SKETCH_REFERENCE")
                else 0.7
            )
            scales[k] = max(10, min(v * 0.12, 20000))
        elif k.startswith("length:"):
            weights[k] = 1.5
            scales[k] = max(100, min(v * 0.15, 40000))
        elif k.startswith("source:"):
            weights[k] = 2
            scales[k] = max(10, min(v * 0.15, 100000))
        elif k.startswith("profile:"):
            weights[k] = 0.008
            scales[k] = 3
        elif k.startswith("joint:"):
            weights[k] = 0.08
            scales[k] = max(3, min(v * 0.15, 200))
        else:
            weights[k] = 0.3
            scales[k] = max(10, v * 0.15)
    counts = Counter()
    chosen = []
    budget = 0
    heap = []

    def score(i):
        r = rows[i]
        f = fs[i]
        n = r["actions"]
        value = sum(
            weights[k] * math.log1p(v / (scales[k] + counts[k])) for k, v in f.items()
        )
        # Modest length cost: do not let repeated very long records buy count
        # gains cheaply. No record is rejected solely for size.
        return value / (n**0.8 * (1 + max(0, n - 128) / 128))

    for i, r in enumerate(rows):
        heap.append((-score(i), rank(r["key"]), i, -1))
    heapq.heapify(heap)
    while heap and budget < 500000:
        neg, tie, i, epoch = heapq.heappop(heap)
        if epoch != len(chosen):
            heapq.heappush(heap, (-score(i), tie, i, len(chosen)))
            continue
        chosen.append(i)
        budget += rows[i]["actions"]
        counts.update(fs[i])
    assert 500000 <= budget <= 505000
    freeze(
        OUT / "data/selection-plan.json",
        dict(
            seed=SEED,
            algorithm="lazy concave coverage per Action^0.8; long-history cost; fixed SHA256 ties",
            feature_weights=weights,
            feature_scales=scales,
            selected_keys=[rows[i]["key"] for i in chosen],
            inventory_sha256=digest(OUT / "data/candidate-features.jsonl"),
            unique_actions=budget,
        ),
    )
    return [rows[i] for i in chosen]


def distribution(rows):
    def quant(v):
        v = sorted(x for x in v if x is not None)
        return (
            dict(
                count=len(v),
                p50=v[(len(v) - 1) // 2],
                p90=v[math.ceil(0.9 * len(v)) - 1],
                p99=v[math.ceil(0.99 * len(v)) - 1],
                max=v[-1],
            )
            if v
            else None
        )

    ops = Counter()
    ptrs = Counter()
    opr = Counter()
    pr = Counter()
    sources = {}
    bins = {}
    for r in rows:
        ops.update(r["operations"])
        ptrs.update(r["pointer_kinds"])
        opr.update(r["operations"].keys())
        pr.update(r["pointer_kinds"].keys())
        for groups, k in ((sources, r["source"]), (bins, str(binof(r["actions"])))):
            g = groups.setdefault(k, dict(records=0, actions=0))
            g["records"] += 1
            g["actions"] += r["actions"]
    profiles = Counter(
        (
            r["source"],
            r.get("family"),
            tuple(sorted(r["operations"].items())),
            tuple(sorted(r["pointer_kinds"].items())),
        )
        for r in rows
    )
    return dict(
        records=len(rows),
        actions=sum(r["actions"] for r in rows),
        operations=dict(ops),
        operation_records=dict(opr),
        pointers=dict(ptrs),
        pointer_records=dict(pr),
        sources=sources,
        length_bins=bins,
        actions_per_record=quant([r["actions"] for r in rows]),
        max_native_entities_per_record=quant([r["max_native_entities"] for r in rows]),
        max_sketch_atoms_per_record=quant([r["max_sketch_atoms"] for r in rows]),
        max_action_atoms_per_record=quant([r["max_action_atoms"] for r in rows]),
        max_candidate_bank_per_record=quant([r["max_candidate_bank"] for r in rows]),
        multi_entity_slots_per_record=None,
        multi_entity_known_records=0,
        multi_entity_note="Unavailable from comparable cached metadata. Legacy same-token counts in draft inventory are not multi-entity counts and are ignored.",
        advanced_records=sum(
            bool(
                set(r["operations"])
                & {
                    "SweepFeature",
                    "LoftFeature",
                    "ShellFeature",
                    "FilletFeature",
                    "ChamferFeature",
                    "MirrorFeature",
                    "SplitFeature",
                }
            )
            for r in rows
        ),
        records_native_over_guard=sum(
            (r["max_native_entities"] or 0) > 1024 for r in rows
        ),
        records_atoms_over_guard=sum(r["max_action_atoms"] > 2304 for r in rows),
        guard_note="Atoms are not tokenizer positions; per-record maxima are conservative risk indicators, not predicted fallback rates.",
        distinct_count_profiles=len(profiles),
        largest_count_profile_records=max(profiles.values()),
        profile_note="Feature-count profiles are not geometric designs or exact templates.",
        grammar_targets=sum(r["grammar_count"] for r in rows),
        overlay_bytes=sum(r["overlay_bytes"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--inventory-only", action="store_true")
    a = p.parse_args()
    rows = inventory(a.workers)
    eligible = distribution(rows)
    freeze(OUT / "data/eligible-distribution.json", eligible)
    if a.inventory_only:
        return
    chosen = select(rows)
    old = read(OLD / "data/selection.json")
    selection = {
        k: v
        for k, v in old.items()
        if k
        not in {
            "records",
            "fit_record_identities",
            "source_train8k_selection",
            "source_train8k_selection_sha256",
            "nested_train8k_records",
            "ranked_additional_records",
        }
    }
    selection.update(
        records=[r["record"] for r in chosen],
        overlay_root=str(AFS / "experiment"),
        fit_record_identities=[r["record"]["identity"] for r in chosen[:128]],
        distinct_train_records=len(chosen),
        actions_per_epoch=sum(r["actions"] for r in chosen),
        pointer_targets_per_epoch=sum(r["record"]["pointers"] for r in chosen),
        selection_seed=SEED,
        selection_strategy="coverage-balanced complete records; no nesting requirement",
        split_policy_reference=str(OUT / "data/split-policy.json"),
    )
    freeze(OUT / "data/selection.json", selection)
    freeze(
        OUT / "data/split-policy.json",
        dict(
            zero_policy=str(OLD / "data/split-policy.json"),
            internal_dev="unchanged 512 records and checkpoint-selection policy",
            source_identity="Zero2CAD original UUID; one 000-v000 per source",
            design_family_claim="No geometric family disjointness claim. Source operation-family annotations are available separately; they are not design or generator identities.",
        ),
    )
    old_keys = {r["sample_key"] for r in old["records"]}
    old_rows = [
        compact(m)
        for m in lines(OLD / "data/selected-metadata.jsonl")
        if m["sample_key"] in old_keys
    ]
    cache = OUT / "data/selected-native-metadata.jsonl"
    native = {r["key"]: r for r in lines(cache)} if cache.exists() else {}
    tasks = [
        r for r in chosen if r["max_native_entities"] is None and r["key"] not in native
    ]
    print(
        json.dumps({"phase": "small_native_metadata", "records": len(tasks)}),
        flush=True,
    )
    with cache.open("a") as f, ProcessPoolExecutor(a.workers) as pool:
        for i, m in enumerate(pool.map(native_summary, tasks, chunksize=8)):
            native[m["key"]] = m
            f.write(json.dumps(m, sort_keys=True) + "\n")
            if i % 1000 == 0:
                f.flush()
                print(
                    json.dumps({"phase": "small_native_metadata", "done": i + 1}),
                    flush=True,
                )
    for r in chosen:
        if r["key"] in native:
            r.update({k: v for k, v in native[r["key"]].items() if k != "key"})
    freeze(
        OUT / "data/selection-summary.json",
        dict(
            eligible=eligible, old=distribution(old_rows), selected=distribution(chosen)
        ),
    )
    print(
        json.dumps(
            {
                "phase": "selected",
                "records": len(chosen),
                "actions": selection["actions_per_epoch"],
                "sources": distribution(chosen)["sources"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
