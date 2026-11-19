#!/usr/bin/env python3
"""Freeze a deterministic, nested B+ v0.6 Train8K selection from existing outputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPERIMENTS = Path("/mnt/afs/L202500475/experiment")
TRAIN2K_SELECTION = EXPERIMENTS / "pointer-v06-b4-train2k-20261021/data/selection.json"
STAGEONE_INDEX = EXPERIMENTS / "zero2cad-stageone-20261024/job-A-bplus-v06/index.jsonl"
STAGEONE_CONFIG = EXPERIMENTS / "zero2cad-stageone-20261024/job-A-bplus-v06/config.json"
OUTPUT_SELECTION = EXPERIMENTS / "pointer-v06-b4-train8k-20261025/data/selection.json"
SELECTION_SEED = "pointer-v06-train8k-20261025-sha256-rank-v1"
TARGET_RECORDS = 8192
GRAMMAR_SHA256 = "d51ff734758b4a0d563ec30456d4c42d4efe82018b79cd59473b15b96ffc79ec"
IMAGE_PRODUCER = "blender-eight-view-rgb-4"
CAMERA_CONTRACT = "signed-diagonal-orthographic-2"
OVERLAY_SCHEMA = "native-v2-pointer-v06-overlay-v1"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_sample_key(sample_key: str):
    parts = sample_key.split("__")
    if len(parts) != 6:
        raise ValueError(f"malformed Train Ready sample key: {sample_key}")
    dataset, revision, kind, split, row_index, uuid = parts
    if kind != "arrow-row" or split != "train" or not row_index.isdigit() or not uuid:
        raise ValueError(f"unsupported Train Ready source: {sample_key}")
    return {
        "dataset": dataset.replace("-", "/", 1),
        "revision": revision,
        "kind": kind,
        "split": split,
        "row_index": int(row_index),
        "uuid": uuid,
    }, row_index


def identity_for(sample_key: str, variant_id: str):
    physical, row_id = parse_sample_key(sample_key)
    variant = variant_id.split("-", 1)
    if len(variant) != 2:
        raise ValueError(f"malformed variant id: {variant_id}")
    return physical, ["zero2cad100k-train", f"sample-{row_id}", variant[0], variant[1]]


def ranked_pool(index_path: Path, validation_ids):
    rows_by_key = {}
    status_counts = {}
    indexed_rows = 0
    for line_number, line in enumerate(index_path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        indexed_rows += 1
        status_counts[row.get("status", "missing")] = (
            status_counts.get(row.get("status", "missing"), 0) + 1
        )
        if row.get("status") != "ok" or row.get("split") != "train":
            continue
        sample_key = row.get("sample_key")
        if not isinstance(sample_key, str):
            continue
        try:
            physical, identity = identity_for(sample_key, "000-v000")
        except ValueError:
            continue
        if row.get("source_dataset") != physical["dataset"]:
            raise ValueError(
                f"stageone source dataset differs from sample key at line {line_number}"
            )
        if tuple(identity) in validation_ids:
            continue
        artifacts = [
            artifact
            for artifact in row.get("artifacts", [])
            if artifact.get("variant_id") == "000-v000"
            and artifact.get("supervision_version") == "0.6-causal-generative"
        ]
        if len(artifacts) != 1:
            continue
        if sample_key in rows_by_key:
            raise ValueError(f"duplicate Train Ready index identity: {sample_key}")
        rows_by_key[sample_key] = {
            "index": row,
            "artifact": artifacts[0],
            "identity": identity,
            "physical": physical,
        }
    return rows_by_key, {
        "indexed_rows": indexed_rows,
        "status_counts": status_counts,
        "eligible_v06_train_records": len(rows_by_key),
    }


def selected_row(candidate, overlay_root: Path, expected_counts=None):
    index_row, artifact = candidate["index"], candidate["artifact"]
    identity, physical = candidate["identity"], candidate["physical"]
    sample_dir = Path(index_row["sample_dir"]).resolve()
    sample = load(sample_dir / "sample.json")
    if (
        sample.get("schema") != "cad-sample-delivery-v1"
        or sample.get("sample_key") != index_row["sample_key"]
        or sample.get("status", {}).get("train_ready") is not True
    ):
        raise ValueError(
            f"selected sample is not the indexed Train Ready record: {index_row['sample_key']}"
        )
    observed = sample.get("physical_source", {})
    if any(observed.get(name) != value for name, value in physical.items()):
        raise ValueError(
            f"selected physical source identity differs: {index_row['sample_key']}"
        )

    variant_key = artifact["variant_id"]
    variant = sample.get("variants", {}).get(variant_key)
    if variant is None or variant.get("corpus_identity") != identity:
        raise ValueError(f"selected Native variant differs: {index_row['sample_key']}")
    paths = variant["paths"]
    native_record_path = (sample_dir / paths["native"]["record.json"]).resolve()
    native_root = native_record_path.parent
    native = load(native_record_path)
    producer_hashes = variant["producer_hashes"]
    if (
        native.get("identity") != identity
        or native.get("admission", {}).get("status") != "PASS"
        or native.get("record_pack_sha256") != producer_hashes.get("record_pack_sha256")
    ):
        raise ValueError(
            f"selected Native record identity differs: {index_row['sample_key']}"
        )
    record_pack = native_root / "record.pack"
    crs_path = sample_dir / paths["crs"]
    if not record_pack.is_file() or record_pack.stat().st_size == 0:
        raise FileNotFoundError(f"selected Native pack is unavailable: {record_pack}")
    if not crs_path.is_file() or crs_path.stat().st_size == 0:
        raise FileNotFoundError(f"selected CRS is unavailable: {crs_path}")

    image_info = sample["modalities"]["images"]
    if (
        image_info.get("producer") != IMAGE_PRODUCER
        or image_info.get("camera_contract") != CAMERA_CONTRACT
        or len(image_info.get("views", ())) != 8
    ):
        raise ValueError(f"selected image protocol differs: {index_row['sample_key']}")
    image_manifest = (sample_dir / image_info["b4_manifest"]).resolve()
    if not image_manifest.is_file() or image_manifest.stat().st_size == 0:
        raise FileNotFoundError(
            f"selected image manifest is unavailable: {image_manifest}"
        )
    image_document = load(image_manifest)
    if image_document.get("format") != "stage2-eight-view-images-v1":
        raise ValueError(
            f"selected image manifest has an unsupported format: {image_manifest}"
        )
    image_entries = [
        entry
        for entry in image_document.get("entries", ())
        if tuple(entry.get("corpus_identity", ())) == tuple(identity)
    ]
    if len(image_entries) != 1:
        raise ValueError(
            f"selected Train2K image manifest lacks one identity: {index_row['sample_key']}"
        )
    image_views = image_entries[0].get("views", ())
    if (
        len(image_views) != 8
        or [view.get("view_index") for view in image_views] != list(range(8))
        or any(
            view.get("source") != "canonical_render"
            or view.get("renderer_version") != IMAGE_PRODUCER
            for view in image_views
        )
    ):
        raise ValueError(
            f"selected image manifest differs from Train2K protocol: {image_manifest}"
        )
    image_root = image_manifest.parent.resolve()
    for image_view in image_views:
        image_path = (image_root / image_view["locator"]).resolve()
        if (
            not image_path.is_relative_to(image_root)
            or not image_path.is_file()
            or image_path.stat().st_size == 0
        ):
            raise FileNotFoundError(
                f"selected canonical image is unavailable: {image_path}"
            )

    v05_path = sample_dir / paths["pointer_v05"]
    v05_overlay = load(v05_path)
    v05_anchor_files = dict(v05_overlay["evidence"]["anchor"]["files"])
    v05_sources = {
        item["role"]: item for item in v05_overlay["evidence"]["source_artifacts"]
    }
    if (
        v05_overlay.get("schema") != "native-v2-pointer-v05-overlay-v1"
        or tuple(v05_overlay["evidence"]["anchor"]["identity"]) != tuple(identity)
        or v05_overlay["evidence"]["execution_id"] != variant["execution_id"]
        or v05_anchor_files.get("record.pack") != producer_hashes["record_pack_sha256"]
        or v05_sources["crs"]["sha256"] != producer_hashes["crs_sha256"]
    ):
        raise ValueError(
            f"selected packaged v0.5 eligibility evidence differs: {v05_path}"
        )

    overlay_path = Path(artifact["path"]).resolve()
    if not overlay_path.is_relative_to(overlay_root):
        raise ValueError(f"selected v0.6 overlay escapes overlay root: {overlay_path}")
    overlay = load(overlay_path)
    supervision = overlay["supervision"]
    source_crs = next(
        item
        for item in overlay["evidence"]["source_artifacts"]
        if item["role"] == "crs"
    )
    if (
        overlay.get("schema") != OVERLAY_SCHEMA
        or overlay.get("producer_version") != "b3-causal-bplus-v1"
        or tuple(overlay["evidence"]["anchor"]["identity"]) != tuple(identity)
        or overlay["evidence"]["execution_id"] != variant["execution_id"]
        or supervision.get("execution", {}).get("execution_id")
        != variant["execution_id"]
        or supervision.get("supervision_version") != "0.6-causal-generative"
        or supervision.get("grammar_vocabulary_sha256") != GRAMMAR_SHA256
        or source_crs.get("sha256") != producer_hashes.get("crs_sha256")
        or overlay.get("source_crs_sha256") != producer_hashes.get("crs_sha256")
    ):
        raise ValueError(
            f"selected v0.6 overlay identity or contract differs: {overlay_path}"
        )
    actions = len(supervision["command"]["action_boundaries"])
    pointers = len(supervision["pointer_targets"])
    if (
        actions != artifact.get("actions")
        or pointers != artifact.get("pointers")
        or expected_counts
        and (actions, pointers) != expected_counts
    ):
        raise ValueError(f"selected v0.6 target counts differ: {overlay_path}")

    return {
        "identity": identity,
        "sample_key": index_row["sample_key"],
        "physical_source": physical,
        "group_id": sample_dir.parents[2].name,
        "variant_key": variant_key,
        "overlay": overlay_path.relative_to(overlay_root).as_posix(),
        "native_record": str(native_record_path),
        "record_pack_sha256": producer_hashes["record_pack_sha256"],
        "crs_sha256": producer_hashes["crs_sha256"],
        "execution_id": variant["execution_id"],
        "image_source": "canonical_render",
        "image_manifest": str(image_manifest),
        "actions": actions,
        "pointers": pointers,
        "command_atoms": len(supervision["command"]["tokens"]),
    }


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def length_stats(rows):
    values = [row["command_atoms"] for row in rows]
    return {
        "records": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
        "max": max(values),
        "mean": round(statistics.mean(values), 3),
    }


def prior_train2k_lengths(selection_path, rows):
    base = selection_path.parent
    lengths = []
    for row in rows:
        overlay = load(base / row["overlay"])
        lengths.append(len(overlay["supervision"]["command"]["tokens"]))
    return length_stats([{"command_atoms": value} for value in lengths])


def write_json(path: Path, document):
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"refusing to replace a different frozen artifact: {path}")
        return
    with path.open("xb") as stream:
        stream.write(payload)


def prepare(args):
    train2k_path = args.train2k_selection.resolve()
    pool_index_path = args.pool_index.resolve()
    output_path = args.selection.resolve()
    overlay_root = args.overlay_root.resolve()
    train2k = load(train2k_path)
    if (
        train2k.get("schema") != "pointer-v06-b4-train2k-selection-v1"
        or train2k.get("selection_purpose") != "full_train2k"
        or len(train2k.get("records", ())) != 2048
        or len(train2k.get("validation_records", ())) != 128
    ):
        raise ValueError("source is not the frozen full Train2K selection")
    validation_ids = {tuple(row["identity"]) for row in train2k["validation_records"]}
    pool, pool_summary = ranked_pool(pool_index_path, validation_ids)
    baseline = train2k["records"]
    baseline_by_identity = {tuple(row["identity"]): row for row in baseline}
    if len(baseline_by_identity) != 2048:
        raise ValueError("Train2K baseline has duplicate identities")

    nested_candidates = []
    for identity, old_row in baseline_by_identity.items():
        candidate = pool.get(old_row["sample_key"])
        if candidate is None or tuple(candidate["identity"]) != identity:
            raise ValueError(
                f"Train2K identity is missing from the v0.6 production pool: {old_row['sample_key']}"
            )
        nested_candidates.append((candidate, old_row))

    nested_keys = {
        candidate["index"]["sample_key"] for candidate, _ in nested_candidates
    }
    used_physical = {
        (
            parse_sample_key(row["sample_key"])[0]["dataset"],
            parse_sample_key(row["sample_key"])[0]["uuid"],
        )
        for row in baseline
    }
    extra_candidates = [
        candidate for key, candidate in pool.items() if key not in nested_keys
    ]
    extra_candidates.sort(
        key=lambda candidate: (
            hashlib.sha256(
                f"{args.seed}|{candidate['index']['sample_key']}".encode()
            ).hexdigest(),
            candidate["index"]["sample_key"],
        )
    )
    extras = []
    identities = set(baseline_by_identity)
    for candidate in extra_candidates:
        physical_key = (candidate["physical"]["dataset"], candidate["physical"]["uuid"])
        identity = tuple(candidate["identity"])
        if identity in identities or physical_key in used_physical:
            continue
        extras.append(candidate)
        identities.add(identity)
        used_physical.add(physical_key)
        if len(extras) == TARGET_RECORDS - len(baseline):
            break
    if len(extras) != TARGET_RECORDS - len(baseline):
        raise ValueError(
            f"eligible production pool only supplied {len(extras)} of 6144 new records"
        )

    records = []
    selected_candidates = nested_candidates + [
        (candidate, None) for candidate in extras
    ]

    def validate_selected(item):
        candidate, old_row = item
        expected_counts = (old_row["actions"], old_row["pointers"]) if old_row else None
        return selected_row(candidate, overlay_root, expected_counts=expected_counts)

    with ThreadPoolExecutor(max_workers=args.asset_workers) as workers:
        for number, record in enumerate(
            workers.map(validate_selected, selected_candidates), 1
        ):
            records.append(record)
            if number % 256 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "selected_asset_checks",
                            "done": number,
                            "total": TARGET_RECORDS,
                        }
                    ),
                    flush=True,
                )
    if len({tuple(row["identity"]) for row in records}) != TARGET_RECORDS:
        raise ValueError("selected Train8K identities are not distinct")
    if {tuple(row["identity"]) for row in records} & validation_ids:
        raise ValueError("selected Train8K records overlap fixed E1")

    validation_records = []
    for row in train2k["validation_records"]:
        validation_records.append(
            {
                **row,
                "overlay": (
                    Path("pointer-v06-b4-train2k-20261021/data") / row["overlay"]
                ).as_posix(),
            }
        )
        validation_overlay = overlay_root / validation_records[-1]["overlay"]
        if not validation_overlay.is_file():
            raise FileNotFoundError(
                f"fixed E1 v0.6 overlay is unavailable: {validation_overlay}"
            )

    actions = sum(row["actions"] for row in records)
    pointers = sum(row["pointers"] for row in records)
    selection = {
        "schema": "pointer-v06-b4-train2k-selection-v1",
        "representation": "pointer/0.3",
        "supervision": "0.6-causal-generative",
        "grammar_vocabulary_sha256": GRAMMAR_SHA256,
        "b3_base_commit": train2k["b3_base_commit"],
        "b3_archived_fix_commit": train2k["b3_archived_fix_commit"],
        "source_train2k_selection": str(train2k_path),
        "source_stageone_index": str(pool_index_path),
        "source_stageone_config": str(STAGEONE_CONFIG.resolve()),
        "overlay_root": str(overlay_root),
        "selection_seed": args.seed,
        "selection_strategy": "nested_train2k_then_sha256_ranked_v06_pool",
        "distinct_train_records": len(records),
        "fixed_validation_records": len(validation_records),
        "nested_train2k_records": len(baseline),
        "ranked_additional_records": len(extras),
        "fit_record_identities": train2k["fit_record_identities"],
        "records": records,
        "validation_records": validation_records,
        "actions_per_epoch": actions,
        "pointer_targets_per_epoch": pointers,
        "training_image_protocol": train2k["training_image_protocol"],
        "fixed_validation_image_protocol": train2k["fixed_validation_image_protocol"],
        "selection_purpose": "full_train8k",
    }
    write_json(output_path, selection)
    summary = {
        "selection": str(output_path),
        "source_stageone_index": str(pool_index_path),
        "selection_seed": args.seed,
        "source_pool": pool_summary,
        "training_records": len(records),
        "nested_train2k_records": len(baseline),
        "additional_records": len(extras),
        "actions_per_epoch": actions,
        "pointer_targets_per_epoch": pointers,
        "command_atom_lengths": length_stats(records),
        "train2k_command_atom_lengths": prior_train2k_lengths(train2k_path, baseline),
        "fixed_e1_records": len(validation_records),
    }
    write_json(output_path.with_name("selection-summary.json"), summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train2k-selection", type=Path, default=TRAIN2K_SELECTION)
    parser.add_argument("--pool-index", type=Path, default=STAGEONE_INDEX)
    parser.add_argument("--overlay-root", type=Path, default=EXPERIMENTS)
    parser.add_argument("--selection", type=Path, default=OUTPUT_SELECTION)
    parser.add_argument("--seed", default=SELECTION_SEED)
    parser.add_argument("--asset-workers", type=int, default=16)
    args = parser.parse_args()
    if args.asset_workers < 1:
        parser.error("--asset-workers must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
