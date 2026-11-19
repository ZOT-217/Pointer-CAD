#!/usr/bin/env python3
"""Generate a versioned B3 v0.6 Train2K overlay selection from certified assets.

Run this with the cadquery2crs Python 3.11 environment. This calls the B3
producer directly; it does not replay OCC or convert supervision inside B4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SELECTION = Path(
    "/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context/train2k-selection.json"
)
FIXED_INDEX = ROOT / "config/pointer_v05_scaleup/index.json"
B3_SOURCE = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
)
B3_BASE_COMMIT = "1a358209307e32d377aaff8325e5c3df70da4e51"
B3_ARCHIVED_FIX_COMMIT = "af58b1b62a90d5f43b9a270e358b92c6a7d41918"
CORPUS_ROOT = Path("/mnt/afs/L202500475/cadquery2crs-native-v2-certified-9k")
IMAGE_INDEX = ROOT / "config/stage2_expanded9k_zero2cad_arrow_index.json"
ARROW_ROOT = Path(
    "/mnt/afs/L202500475/outputs/data/sources/huggingface/Zero-To-CAD-100k"
)
GRAMMAR_SHA256 = "d51ff734758b4a0d563ec30456d4c42d4efe82018b79cd59473b15b96ffc79ec"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output_name(identity, split):
    digest = hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()[:24]
    return f"overlays/{split}/{digest}.json"


def import_b3(source):
    sys.path.insert(0, str(source.resolve() / "src"))
    from cadquery2crs.supervision.native_v2_overlay_v06 import (
        compile_native_v2_overlay_v06,
        deserialize_native_v2_overlay_v06,
        _serialize_validated_native_v2_overlay_v06,
    )

    return (
        compile_native_v2_overlay_v06,
        deserialize_native_v2_overlay_v06,
        _serialize_validated_native_v2_overlay_v06,
    )


def generate_one(source_overlay, crs_path, output, *, b3):
    compile_overlay, deserialize_overlay, serialize_overlay = b3
    source_overlay, crs_path, output = map(Path, (source_overlay, crs_path, output))
    if output.exists():
        overlay = deserialize_overlay(output.read_bytes())
        require(
            overlay.source_crs_sha256 == file_sha(crs_path),
            f"existing v0.6 overlay belongs to a different CRS: {output}",
        )
    else:
        overlay = compile_overlay(source_overlay.read_bytes(), crs_path)
        payload = serialize_overlay(overlay)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=output.name + ".", suffix=".tmp", dir=output.parent
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, output)
        finally:
            os.unlink(temporary)
    sample = overlay.supervision
    require(
        sample.supervision_version == "0.6-causal-generative"
        and sample.profile.version == "0.3"
        and sample.grammar_vocabulary_sha256 == GRAMMAR_SHA256,
        "B3 producer returned an incompatible grammar",
    )
    return overlay


def train_row(source, output, *, b3):
    sample_dir = Path(source["sample_dir"]).resolve()
    sample = read_json(sample_dir / "sample.json")
    variant = sample["variants"][source["variant_key"]]
    identity = source["identity"]
    require(
        variant["corpus_identity"] == identity
        and sample["status"]["train_ready"] is True,
        "Train2K physical sample or variant changed",
    )
    paths = variant["paths"]
    crs = sample_dir / paths["crs"]
    relative = output_name(identity, "train")
    overlay = generate_one(
        sample_dir / paths["pointer_v05"], crs, output / relative, b3=b3
    )
    require(
        tuple(overlay.evidence.anchor.identity) == tuple(identity)
        and len(overlay.supervision.command.action_boundaries) == source["actions"]
        and len(overlay.supervision.pointer_targets) == source["pointer_targets"],
        "new B3 overlay differs from selected Train2K identity or target counts",
    )
    require(
        overlay.source_crs_sha256 == variant["producer_hashes"]["crs_sha256"],
        "new B3 overlay differs from packaged CRS identity",
    )
    return {
        "identity": identity,
        "sample_key": source["sample_key"],
        "overlay": relative,
        "source_overlay": str(sample_dir / paths["pointer_v05"]),
        "native_record": str(sample_dir / paths["native"]["record.json"]),
        "record_pack_sha256": variant["producer_hashes"]["record_pack_sha256"],
        "crs_sha256": overlay.source_crs_sha256,
        "execution_id": variant["execution_id"],
        "image_source": "canonical_render",
        "image_manifest": str(
            sample_dir / sample["modalities"]["images"]["b4_manifest"]
        ),
        "actions": len(overlay.supervision.command.action_boundaries),
        "pointers": len(overlay.supervision.pointer_targets),
    }


def fixed_e1_rows(index, output, limit, *, b3):
    heldout = [row for row in index["records"] if row["phase"] == "heldout"]
    require(len(heldout) == 128, "fixed E1 source identity set differs")
    heldout = sorted(heldout, key=lambda row: tuple(row["identity"]))[:limit]
    manifests, anchors = {}, {}
    result = []
    for source in heldout:
        shard_id = source["shard"]
        shard = index["shards"][shard_id]
        if shard_id not in manifests:
            manifests[shard_id] = {
                row["record_id"]: row
                for row in read_json(Path(shard["release"]) / "manifest.json")[
                    "entries"
                ]
            }
            anchors[shard_id] = {
                row["anchor"]["record_id"]: row
                for row in read_json(shard["anchors"])["certified"]
            }
        entry = manifests[shard_id][source["record_id"]]
        source_overlay = Path(shard["release"]) / entry["artifact"]
        prior = read_json(source_overlay)
        crs = Path(
            next(
                item["path"]
                for item in prior["evidence"]["source_artifacts"]
                if item["role"] == "crs"
            )
        )
        identity = source["identity"]
        relative = output_name(identity, "fixed_e1")
        overlay = generate_one(source_overlay, crs, output / relative, b3=b3)
        require(
            tuple(overlay.evidence.anchor.identity) == tuple(identity)
            and len(overlay.supervision.command.action_boundaries) == source["actions"]
            and len(overlay.supervision.pointer_targets)
            == source["target_counts"]["pointer_targets"],
            "new B3 overlay differs from fixed E1 identity or target counts",
        )
        anchor = anchors[shard_id][source["record_id"]]
        native_root = (CORPUS_ROOT / anchor["record_path"]).resolve()
        expected_crs = next(
            item["sha256"]
            for item in prior["evidence"]["source_artifacts"]
            if item["role"] == "crs"
        )
        require(
            native_root.is_relative_to(CORPUS_ROOT)
            and overlay.source_crs_sha256 == expected_crs,
            "fixed E1 Native or CRS source differs",
        )
        result.append(
            {
                "identity": identity,
                "record_id": source["record_id"],
                "overlay": relative,
                "source_overlay": str(source_overlay),
                "native_record": str(native_root / "record.json"),
                "record_pack_sha256": entry["record_pack_sha256"],
                "crs_sha256": overlay.source_crs_sha256,
                "execution_id": entry["execution_id"],
                "image_source": "fixed_arrow",
                "image_index": str(IMAGE_INDEX),
                "arrow_root": str(ARROW_ROOT),
                "actions": len(overlay.supervision.command.action_boundaries),
                "pointers": len(overlay.supervision.pointer_targets),
            }
        )
    return result


def prepare(args):
    source = read_json(args.source_selection)
    fixed = read_json(args.fixed_index)
    require(
        source["schema"] == "pointer-v05-b4-train2k-selection-v1"
        and fixed["schema"] == "pointer-v05-b4-scaleup-index-v1",
        "source selection/index schema differs",
    )
    train_limit = (
        len(source["records"]) if args.train_limit is None else args.train_limit
    )
    validation_limit = 128 if args.validation_limit is None else args.validation_limit
    require(
        1 <= train_limit <= len(source["records"]) and 1 <= validation_limit <= 128,
        "requested selection size is outside certified source sets",
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    b3 = import_b3(args.b3_source)
    records = []
    for i, original in enumerate(source["records"][:train_limit], 1):
        records.append(train_row(original, output, b3=b3))
        if i % 32 == 0 or i == train_limit:
            print(
                json.dumps(
                    {"phase": "train_overlays", "done": i, "total": train_limit}
                ),
                flush=True,
            )
    validation = fixed_e1_rows(fixed, output, validation_limit, b3=b3)
    fit_ids = [row["identity"] for row in records[: min(128, len(records))]]
    selection = {
        "schema": "pointer-v06-b4-train2k-selection-v1",
        "representation": "pointer/0.3",
        "supervision": "0.6-causal-generative",
        "grammar_vocabulary_sha256": GRAMMAR_SHA256,
        "b3_base_commit": B3_BASE_COMMIT,
        "b3_archived_fix_commit": B3_ARCHIVED_FIX_COMMIT,
        "source_train2k_selection": str(args.source_selection.resolve()),
        "source_train2k_selection_sha256": file_sha(args.source_selection),
        "source_fixed_index": str(args.fixed_index.resolve()),
        "source_fixed_index_sha256": file_sha(args.fixed_index),
        "distinct_train_records": len(records),
        "fixed_validation_records": len(validation),
        "fit_record_identities": fit_ids,
        "records": records,
        "validation_records": validation,
        "actions_per_epoch": sum(row["actions"] for row in records),
        "pointer_targets_per_epoch": sum(row["pointers"] for row in records),
        "training_image_protocol": "blender-eight-view-rgb-4",
        "fixed_validation_image_protocol": "legacy Arrow image_0..image_7",
        "selection_purpose": "full_train2k"
        if len(records) == 2048 and len(validation) == 128
        else "smoke",
    }
    target = output / "selection.json"
    payload = (json.dumps(selection, indent=2, sort_keys=True) + "\n").encode()
    if target.exists():
        require(
            target.read_bytes() == payload,
            "existing v0.6 selection differs from requested source or size",
        )
    else:
        with target.open("xb") as stream:
            stream.write(payload)
    print(
        json.dumps(
            {
                "phase": "complete",
                "selection": str(target),
                "train_records": len(records),
                "fixed_e1_records": len(validation),
                "actions_per_epoch": selection["actions_per_epoch"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-selection", type=Path, default=SOURCE_SELECTION)
    parser.add_argument("--fixed-index", type=Path, default=FIXED_INDEX)
    parser.add_argument("--b3-source", type=Path, default=B3_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
