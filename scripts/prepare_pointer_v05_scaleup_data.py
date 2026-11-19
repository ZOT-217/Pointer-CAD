#!/usr/bin/env python3
"""Select and bind the fixed B4 scale-up split with the accepted B3 compiler."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
AFS = Path("/mnt/afs/L202500475")
NATIVE_ROOT = AFS / "cadquery2crs-native-v2-certified-9k"
NATIVE_RELEASE = NATIVE_ROOT / "outputs/native-v2-certified-9k-v3"
CORPUS_ROOT = AFS / "outputs/data/corpus"
B3_SOURCE = AFS / "outputs/data/legacy/worktree-artifacts/cadquery2crs-pointer-v02"
B3_COMMIT = "88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27"
PINNED_NATIVE_MANIFEST_SHA256 = (
    "c63384912da374bde46a7976d066992ec03f3dc290f34f8ec6393c09bd6d8b50"
)
IMAGE_INDEX = ROOT / "config/stage2_expanded9k_zero2cad_arrow_index.json"
BR_ACTIONS = AFS / "cad-representation-gap-audit-20261016/action-metrics.jsonl"
OLD_B3 = B3_SOURCE / "outputs/pointer-v05-certified-32-20261015/manifest.json"
SMALL = ROOT / "config/pointer_v05_scaleup"
DATA = ROOT / "outputs/pointer-v05-scaleup-data-20261016"
SEED = "pointer-v05-b4-scaleup-20261016"
MAX_LIST = 64
MAX_ACTION_ATOMS = 2048


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable(value):
    return hashlib.sha256((SEED + "|" + value).encode()).hexdigest()


def original(identity):
    return tuple(identity[:2])


def row_features(actions):
    families = {row["family"] for row in actions}
    kinds = {kind for row in actions for kind in row["pointer_kinds"]}
    edges = [
        n
        for row in actions
        for path, n in row["selection_groups"].items()
        if row["family"] in {"FilletFeature", "ChamferFeature"}
        and path.endswith(".input_entities.edges[]")
    ]
    banks = [n for row in actions for n in row["legacy_bank_candidate_counts"]]
    features = {"family:" + f for f in families} | {"kind:" + k for k in kinds}
    if any(2 <= n <= 31 for n in edges):
        features.add("ordinary_edge_list")
    if any(32 <= n <= 64 for n in edges):
        features.add("medium_edge_list")
    for size in banks:
        features.add(
            "bank:"
            + (
                "1-8"
                if size <= 8
                else "9-32"
                if size <= 32
                else "33-128"
                if size <= 128
                else ">128"
            )
        )
    count = len(actions)
    features.add(
        "complexity:" + ("short" if count <= 5 else "medium" if count <= 15 else "long")
    )
    return (
        features,
        max(edges, default=0),
        max((row["tokens"] for row in actions), default=0),
    )


def choose(pool, count, used, *, pilot=False):
    targets = {
        "ordinary_edge_list": 12,
        "medium_edge_list": 2,
        "complexity:short": 20,
        "complexity:medium": 32,
        "complexity:long": 10,
        "kind:EDGE": 24,
        "kind:FACE": 16,
        "kind:BODY": 20,
        "kind:PROFILE": 20,
        "bank:1-8": 8,
        "bank:9-32": 8,
        "bank:33-128": 8,
        "bank:>128": 4,
    }
    for family in (
        "BooleanFeature",
        "ChamferFeature",
        "ExtrudeFeature",
        "FilletFeature",
        "LoftFeature",
        "MirrorFeature",
        "RevolveFeature",
        "ShellFeature",
        "Sketch",
        "SplitFeature",
        "SweepFeature",
        "TransformFeature",
    ):
        targets["family:" + family] = 3 if pilot else 2
    selected, coverage = [], Counter()
    available = [row for row in pool if original(row["identity"]) not in used]
    for _ in range(count):
        if not available:
            raise RuntimeError(f"only {len(selected)}/{count} eligible identities")
        candidate = max(
            available,
            key=lambda r: (
                sum(
                    (targets[f] - coverage[f] > 0) / max(1, targets[f])
                    for f in r["features"]
                    if f in targets
                ),
                -int(stable(r["identity"][1])[:16], 16),
            ),
        )
        selected.append(candidate)
        coverage.update(candidate["features"])
        used.add(original(candidate["identity"]))
        available.remove(candidate)
    return selected, dict(coverage)


def select():
    native_bytes = (NATIVE_RELEASE / "manifest.json").read_bytes()
    if hashlib.sha256(native_bytes).hexdigest() != PINNED_NATIVE_MANIFEST_SHA256:
        raise ValueError(
            "Native release has advanced; preserve the committed selection and exact anchors"
        )
    native_manifest = json.loads(native_bytes)
    if native_manifest["accepted_count"] != len(native_manifest["records"]):
        raise ValueError("Native accepted count differs from static manifest entries")
    image_document = read_json(IMAGE_INDEX)
    images = {tuple(row["corpus_identity"]): row for row in image_document["entries"]}
    old = {original(row["identity"]) for row in read_json(OLD_B3)["entries"]}
    actions = defaultdict(list)
    with BR_ACTIONS.open() as stream:
        for line in stream:
            row = json.loads(line)
            actions[
                (
                    row["dataset"],
                    row["sample_id"],
                    row["source_variant_id"],
                    row["approved_variant_id"],
                )
            ].append(row)
    pool, stress, missing = [], [], Counter()
    for native in native_manifest["records"]:
        key = tuple(native["identity"])
        if key not in images or images[key]["upstream_split"] != "test":
            missing["image_index"] += 1
            continue
        if key not in actions or len(actions[key]) != native["actions"]:
            missing["crs_action_index"] += 1
            continue
        if original(key) in old:
            missing["original_32_excluded"] += 1
            continue
        features, edge_list, action_atoms = row_features(actions[key])
        if edge_list > MAX_LIST or action_atoms > MAX_ACTION_ATOMS:
            stress.append(
                {
                    "record_id": native["record_id"],
                    "identity": key,
                    "max_edge_list": edge_list,
                    "max_action_atoms": action_atoms,
                }
            )
            continue
        pool.append(
            {
                "record_id": native["record_id"],
                "identity": key,
                "native_record": native["record"],
                "native_actions": native["actions"],
                "features": sorted(features),
                "max_edge_list": edge_list,
                "max_action_atoms": action_atoms,
            }
        )
    used = set()
    pilot, pilot_coverage = choose(pool, 128, used, pilot=True)
    validation, validation_coverage = choose(pool, 128, used)
    remaining, remaining_coverage = choose(pool, 384, used)
    train = pilot + remaining
    rows = [
        dict(row, split="train", phase="pilot128" if i < 128 else "train512")
        for i, row in enumerate(train)
    ] + [dict(row, split="validation", phase="heldout") for row in validation]
    if len({original(row["identity"]) for row in rows}) != 640:
        raise ValueError("original CAD identity leaked across split")
    if any(original(row["identity"]) in old for row in validation):
        raise ValueError("original 32 identity entered validation")
    write_json(
        SMALL / "selection.json",
        {
            "schema": "pointer-v05-b4-scaleup-selection-v1",
            "source_native_manifest": str(NATIVE_RELEASE / "manifest.json"),
            "source_native_manifest_sha256": hashlib.sha256(native_bytes).hexdigest(),
            "frozen_manifest_sha256": native_manifest["frozen_manifest_sha256"],
            "image_index_sha256": sha(IMAGE_INDEX),
            "b3_commit": B3_COMMIT,
            "seed": SEED,
            "training_exclusions": {
                "max_edge_list": MAX_LIST,
                "max_action_atoms": MAX_ACTION_ATOMS,
                "stress_inventory": stress,
            },
            "availability": {
                "native_accepted": len(native_manifest["records"]),
                "eligible": len(pool),
                "missing": dict(missing),
            },
            "coverage_prebind": {
                "pilot128": pilot_coverage,
                "validation128": validation_coverage,
                "remaining384": remaining_coverage,
            },
            "records": rows,
        },
    )
    for shard in range(20):
        subset = rows[shard * 32 : (shard + 1) * 32]
        anchors = []
        for row in subset:
            record_root = NATIVE_RELEASE / Path(row["native_record"]).parent
            certificate = read_json(record_root / "geometry_certificate.json")
            binding = read_json(record_root / "execution_bindings.json")
            provenance = certificate["provenance"]
            if (
                tuple(provenance["identity"]) != tuple(row["identity"])
                or not certificate["acceptance"]
                or binding["status"] != "PASS"
            ):
                raise ValueError(
                    f"Native certificate/binding differs: {row['record_id']}"
                )
            native = next(
                entry
                for entry in native_manifest["records"]
                if entry["record_id"] == row["record_id"]
            )
            anchors.append(
                {
                    "record_path": str(record_root.relative_to(NATIVE_ROOT)),
                    "anchor": {
                        "record_id": row["record_id"],
                        "identity": row["identity"],
                        "run_id": provenance["run_id"],
                        "replay_id": provenance["replay_id"],
                        "resolver_commit": provenance["implementation"][
                            "source_commit"
                        ],
                        "files": sorted(native["files_sha256"].items()),
                    },
                    "actions": row["native_actions"],
                    "pointers": len(binding["pointer_targets"]),
                    "declarations": len(binding["declarations"]),
                }
            )
        write_json(
            SMALL / "anchors" / f"shard-{shard:02d}.json",
            {"schema": "native-v2-b3-pinned-evidence-v1", "certified": anchors},
        )
    print(
        json.dumps(
            {
                "selected": len(rows),
                "train": len(train),
                "validation": len(validation),
                "eligible": len(pool),
                "stress_excluded": len(stress),
                "missing": dict(missing),
            }
        )
    )


def build(start_shard, limit_shards):
    selection = read_json(SMALL / "selection.json")
    if selection["b3_commit"] != B3_COMMIT:
        raise ValueError("B3 compiler pin differs")
    for shard in range(start_shard, min(start_shard + limit_shards, 20)):
        release = DATA / "releases" / f"shard-{shard:02d}"
        anchors = SMALL / "anchors" / f"shard-{shard:02d}.json"
        env = {**os.environ, "PYTHONPATH": str(B3_SOURCE / "src")}
        if not (release / "manifest.json").is_file():
            command = [
                "/root/miniconda/envs/cadquery2crs/bin/python",
                str(B3_SOURCE / "scripts/prepare_native_v2_pointer_v05_overlay.py"),
                "--corpus-root",
                str(NATIVE_ROOT),
                "--anchors",
                str(anchors),
                "--all-anchors",
                "--output",
                str(release),
                "--release-id",
                f"pointer-v05-b4-scaleup-shard-{shard:02d}-20261016",
                "--compiler-commit",
                B3_COMMIT,
            ]
            subprocess.run(command, cwd=B3_SOURCE, env=env, check=True)
        print(
            json.dumps(
                {
                    "shard": shard,
                    "status": "published",
                    "manifest": str(release / "manifest.json"),
                }
            ),
            flush=True,
        )


def finalize():
    selection = read_json(SMALL / "selection.json")
    by_id = {row["record_id"]: row for row in selection["records"]}
    entries = []
    statistics = {
        phase: {
            "records": 0,
            "actions": 0,
            "pointer_targets": Counter(),
            "operation_actions": Counter(),
            "edge_list_sizes": Counter(),
            "bank_size_buckets": Counter(),
        }
        for phase in ("pilot128", "train512", "heldout")
    }
    for shard in range(20):
        release = DATA / "releases" / f"shard-{shard:02d}"
        manifest = read_json(release / "manifest.json")
        if (
            manifest["compiler"]["source_commit"] != B3_COMMIT
            or len(manifest["entries"]) != 32
        ):
            raise ValueError(f"incomplete B3 shard {shard}")
        anchors = SMALL / "anchors" / f"shard-{shard:02d}.json"
        anchor_by_id = {
            a["anchor"]["record_id"]: a for a in read_json(anchors)["certified"]
        }
        for entry in manifest["entries"]:
            row = by_id[entry["record_id"]]
            if (
                tuple(entry["identity"]) != tuple(row["identity"])
                or entry["record_pack_sha256"]
                != dict(anchor_by_id[entry["record_id"]]["anchor"]["files"])[
                    "record.pack"
                ]
            ):
                raise ValueError(f"B3/Native anchor differs: {entry['record_id']}")
            entries.append(
                {
                    "record_id": entry["record_id"],
                    "identity": entry["identity"],
                    "split": row["split"],
                    "phase": row["phase"],
                    "shard": shard,
                    "actions": entry["actions"],
                    "target_counts": dict(entry["target_counts"]),
                    "overlay_sha256": entry["sha256"],
                }
            )
            overlay = read_json(release / entry["artifact"])["supervision"]
            banks = overlay["candidate_banks"]
            for target in overlay["pointer_targets"]:
                bank_index = target["candidate_bank"]
                bank = (
                    banks[bank_index]
                    if isinstance(bank_index, int) and 0 <= bank_index < len(banks)
                    else None
                )
                if bank is None or not 0 <= target["target_index"] < len(
                    bank["candidates"]
                ):
                    raise ValueError(
                        f"invalid Pointer target index: {entry['record_id']}"
                    )
                if (
                    bank["candidates"][target["target_index"]]["key"]
                    != target["target_candidate"]
                ):
                    raise ValueError(
                        f"Pointer target/bank mismatch: {entry['record_id']}"
                    )
            phases = (
                ("pilot128", "train512")
                if row["phase"] == "pilot128"
                else (("train512",) if row["phase"] == "train512" else ("heldout",))
            )
            for phase in phases:
                stats = statistics[phase]
                stats["records"] += 1
                stats["actions"] += entry["actions"]
                stats["operation_actions"].update(overlay["command"]["operations"])
                stats["pointer_targets"].update(
                    p["kind"] for p in overlay["pointer_targets"]
                )
                edge_by_action = Counter(
                    p["action_index"]
                    for p in overlay["pointer_targets"]
                    if p["kind"] == "EDGE"
                )
                for action, count in edge_by_action.items():
                    if overlay["command"]["operations"][action] in {
                        "FilletFeature",
                        "ChamferFeature",
                    }:
                        stats["edge_list_sizes"][
                            "1"
                            if count == 1
                            else "2-7"
                            if count < 8
                            else "8-31"
                            if count < 32
                            else "32-64"
                            if count <= 64
                            else ">64"
                        ] += 1
                for target in overlay["pointer_targets"]:
                    size = len(
                        overlay["candidate_banks"][target["candidate_bank"]][
                            "candidates"
                        ]
                    )
                    stats["bank_size_buckets"][
                        "1-8"
                        if size <= 8
                        else "9-32"
                        if size <= 32
                        else "33-128"
                        if size <= 128
                        else ">128"
                    ] += 1
    if len(entries) != 640 or len({original(e["identity"]) for e in entries}) != 640:
        raise ValueError("B3 output missing or leaking records")
    index = {
        "schema": "pointer-v05-b4-scaleup-index-v1",
        "data_root": str(DATA),
        "selection_sha256": sha(SMALL / "selection.json"),
        "source_native_manifest_sha256": selection["source_native_manifest_sha256"],
        "image_index_sha256": selection["image_index_sha256"],
        "b3_commit": B3_COMMIT,
        "shards": [
            {
                "release": str(DATA / "releases" / f"shard-{i:02d}"),
                "anchors": str(SMALL / "anchors" / f"shard-{i:02d}.json"),
                "manifest_sha256": sha(
                    DATA / "releases" / f"shard-{i:02d}" / "manifest.json"
                ),
            }
            for i in range(20)
        ],
        "records": entries,
    }
    write_json(SMALL / "index.json", index)
    train_original = {
        original(row["identity"]) for row in entries if row["split"] == "train"
    }
    validation_original = {
        original(row["identity"]) for row in entries if row["split"] == "validation"
    }
    old_original = {original(row["identity"]) for row in read_json(OLD_B3)["entries"]}
    write_json(
        SMALL / "dataset-stats.json",
        {
            "schema": "pointer-v05-b4-scaleup-stats-v1",
            "source": "certified B3 overlays; upstream Zero2CAD test split reused for internal controlled split",
            "by_phase": statistics,
            "split_integrity": {
                "train_validation_original_identity_overlap": len(
                    train_original & validation_original
                ),
                "validation_original_32_identity_overlap": len(
                    validation_original & old_original
                ),
                "train_original_identities": len(train_original),
                "validation_original_identities": len(validation_original),
                "pilot_is_subset_of_train": True,
            },
            "excluded_stress_records": len(
                selection["training_exclusions"]["stress_inventory"]
            ),
            "training_exclusion_policy": selection["training_exclusions"]
            | {"stress_inventory": "see selection.json"},
        },
    )
    print(
        json.dumps(
            {
                "bound_records": len(entries),
                "train": sum(e["split"] == "train" for e in entries),
                "validation": sum(e["split"] == "validation" for e in entries),
                "actions": sum(e["actions"] for e in entries),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "build", "finalize"))
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--limit-shards", type=int, default=20)
    args = parser.parse_args()
    {
        "select": select,
        "build": lambda: build(args.start_shard, args.limit_shards),
        "finalize": finalize,
    }[args.mode]()
