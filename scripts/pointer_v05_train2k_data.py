"""Train2K selection and the existing B4 reader for sample-centric Train Ready data."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

from models.crs_pointercad.images import Stage2ImageManifest
from models.crs_pointercad.native_v05 import (
    CertifiedPointerV05Corpus,
    CertifiedRecordV05,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/pointer_v05_scaleup/train2k_owner_scale.json"
DEFAULT_FIXED_INDEX = ROOT / "config/pointer_v05_scaleup/index.json"
SELECTION_SCHEMA = "pointer-v05-b4-train2k-selection-v1"
IMAGE_PRODUCER = "blender-eight-view-rgb-4"
CAMERA_CONTRACT = "signed-diagonal-orthographic-2"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_sample_key(sample_key):
    parts = sample_key.split("__")
    if len(parts) != 6:
        raise ValueError(f"malformed AOSS sample key: {sample_key}")
    dataset, revision, kind, split, row, uuid = parts
    if kind != "arrow-row" or split != "train" or not row.isdigit() or not uuid:
        raise ValueError(f"unsupported AOSS sample key: {sample_key}")
    return {
        "dataset": dataset.replace("-", "/", 1),
        "revision": revision,
        "kind": kind,
        "split": split,
        "row_index": int(row),
        "uuid": uuid,
    }


class PackagedSampleCorpus(CertifiedPointerV05Corpus):
    """Expose one archived sample through B4's existing image and B-Rep API."""

    def __init__(self, sample_dir: str | Path, variant_key: str):
        self.root = Path(sample_dir).resolve()
        sample = load(self.root / "sample.json")
        if (
            sample.get("schema") != "cad-sample-delivery-v1"
            or sample["status"].get("train_ready") is not True
        ):
            raise ValueError("sample is not a published Train Ready CAD sample")
        images = sample["modalities"]["images"]
        if (
            images.get("producer") != IMAGE_PRODUCER
            or images.get("camera_contract") != CAMERA_CONTRACT
        ):
            raise ValueError(
                "sample does not use the canonical eight-view rendering protocol"
            )
        self.manifest = sample
        self.images = Stage2ImageManifest(self.root / images["b4_manifest"])
        self.records = {}
        self.counts = Counter()
        variants = sample["variants"]
        if variant_key not in variants:
            raise ValueError(f"selected variant is absent: {variant_key}")
        variant = variants[variant_key]
        identity = tuple(variant["corpus_identity"])
        paths = variant["paths"]
        native_root = self.root / Path(paths["native"]["record.json"]).parent
        native = load(native_root / "record.json")
        producer_hashes = variant["producer_hashes"]
        if (
            native["identity"] != list(identity)
            or native["admission"]["status"] != "PASS"
            or native["record_pack_sha256"] != producer_hashes["record_pack_sha256"]
        ):
            raise ValueError(f"packaged Native identity differs: {identity}")
        overlay = load(self.root / paths["pointer_v05"])
        if (
            overlay.get("schema") != "native-v2-pointer-v05-overlay-v1"
            or tuple(overlay["evidence"]["anchor"]["identity"]) != identity
            or overlay["evidence"]["execution_id"] != variant["execution_id"]
        ):
            raise ValueError(f"packaged Pointer v0.5 identity differs: {identity}")
        anchor_files = dict(overlay["evidence"]["anchor"]["files"])
        source_artifacts = {
            item["role"]: item for item in overlay["evidence"]["source_artifacts"]
        }
        if (
            anchor_files.get("record.pack") != producer_hashes["record_pack_sha256"]
            or source_artifacts["crs"]["sha256"] != producer_hashes["crs_sha256"]
        ):
            raise ValueError(
                f"packaged producer hashes differ from Pointer evidence: {identity}"
            )
        evidence = dict(overlay["evidence"])
        evidence["source_artifacts"] = [
            {**item, "path": str(self.root / paths["crs"])}
            if item["role"] == "crs"
            else item
            for item in evidence["source_artifacts"]
        ]
        overlay = {**overlay, "evidence": evidence}
        conditioning = native["conditioning"]
        supervision = {
            **overlay["supervision"],
            "conditioning": {key: conditioning[key] for key in ("text", "source")},
        }
        entry = {
            "record_pack_sha256": native["record_pack_sha256"],
            "execution_id": variant["execution_id"],
        }
        self.records[identity] = CertifiedRecordV05(
            identity, supervision, overlay, native_root, entry
        )
        if set(self.records) != set(self.images.entries):
            raise ValueError(
                "packaged B4 image identities differ from selected certified variant"
            )
        self._pack = None
        self._pack_identity = None
        self._use_published_overlay = True


class Train2KCorpus:
    """Keep the current per-record B4 reader behavior over the frozen selection."""

    def __init__(self, selection):
        self.records = {}
        self.by_identity = {}
        self.cache_key_by_identity = {}
        self.active_by_chunk = {}
        try:
            for row in selection["records"]:
                corpus = PackagedSampleCorpus(row["sample_dir"], row["variant_key"])
                identity = tuple(row["identity"])
                if set(corpus.records) != {identity}:
                    raise ValueError(
                        f"selected B4 identity changed: {row['sample_key']}"
                    )
                record = corpus.records[identity]
                action_count = len(record.supervision["command"]["action_boundaries"])
                if action_count != row["actions"]:
                    raise ValueError(
                        f"selected action count changed: {row['sample_key']}"
                    )
                self.records[identity] = record
                self.by_identity[identity] = corpus
                self.cache_key_by_identity[identity] = (
                    row["group_id"],
                    row["chunk_id"],
                )
        except Exception:
            self.close()
            raise

    def collate_record(self, identity, collator):
        return self.by_identity[tuple(identity)].collate_record(identity, collator)

    def state_for(self, identity, action_index):
        key = tuple(identity)
        corpus = self.by_identity[key]
        cache_key = self.cache_key_by_identity[key]
        # Keep the same one-active-pack-per-source-grouping lifetime as the B4 shard reader.
        previous = self.active_by_chunk.get(cache_key)
        if previous is not corpus:
            if previous is not None:
                previous.close()
            self.active_by_chunk[cache_key] = corpus
        return corpus.state_for(key, action_index)

    def close(self):
        for corpus in self.by_identity.values():
            corpus.close()
        self.by_identity.clear()
        self.active_by_chunk.clear()


def validate_selection(selection, *, validation_ids, expected_records=2048):
    if selection.get("schema") != SELECTION_SCHEMA:
        raise ValueError("unsupported Train2K selection schema")
    records = selection.get("records", [])
    identities = [tuple(row["identity"]) for row in records]
    sample_keys = [row["sample_key"] for row in records]
    physical = [
        (row["physical_source"]["dataset"], row["physical_source"]["uuid"])
        for row in records
    ]
    if (
        len(records) != expected_records
        or len(set(identities)) != expected_records
        or len(set(sample_keys)) != expected_records
        or len(set(physical)) != expected_records
    ):
        raise ValueError(
            "Train2K selection is not the requested set of distinct physical records"
        )
    if any(
        row["physical_source"].get("split") != "train"
        or row["physical_source"].get("kind") != "arrow-row"
        for row in records
    ):
        raise ValueError("Train2K selection contains a non-Arrow Train source")
    if any(not row.get("group_id") or not row.get("chunk_id") for row in records):
        raise ValueError(
            "Train2K selection is missing its archived sample chunk identity"
        )
    if set(identities) & set(validation_ids):
        raise ValueError(
            "Train2K selection overlaps the fixed E1 validation identities"
        )
    if len(selection.get("fit_record_identities", [])) != min(128, expected_records):
        raise ValueError("Train2K fixed fitting subset has the wrong size")
    if not set(map(tuple, selection["fit_record_identities"])) <= set(identities):
        raise ValueError("Train2K fitting subset is outside the training selection")
    actions = sum(row["actions"] for row in records)
    pointers = sum(row["pointer_targets"] for row in records)
    if actions != selection.get("actions_per_epoch") or pointers != selection.get(
        "pointer_targets_per_epoch"
    ):
        raise ValueError("Train2K selection budget differs from its selected records")
    return selection


def optimizer_budget(actions_per_epoch, accumulation, epochs):
    if actions_per_epoch <= 0 or accumulation != 8 or epochs != 2:
        raise ValueError(
            "Train2K requires positive actions, eight-action accumulation and two epochs"
        )
    updates_per_epoch = (actions_per_epoch + accumulation - 1) // accumulation
    return {
        "actions_per_epoch": actions_per_epoch,
        "updates_per_epoch": updates_per_epoch,
        "total_updates": epochs * updates_per_epoch,
    }


def _sample_candidate(root, sample_key, chunk_id, validation_ids):
    physical = parse_sample_key(sample_key)
    if physical["split"] != "train":
        raise ValueError("non-Train physical source")
    sample_dir = root / "dataset" / "train" / sample_key
    sample = load(sample_dir / "sample.json")
    observed = sample.get("physical_source", {})
    if sample.get("sample_key") != sample_key or any(
        observed.get(field) != value for field, value in physical.items()
    ):
        raise ValueError("sample physical identity differs from its AOSS index key")
    if (
        sample.get("schema") != "cad-sample-delivery-v1"
        or sample.get("status", {}).get("train_ready") is not True
    ):
        raise ValueError("sample is not Train Ready")
    if len(sample["variants"]) < 1:
        raise ValueError("sample has no certified B3 variant")
    variant_key = sorted(sample["variants"])[0]
    corpus = PackagedSampleCorpus(sample_dir, variant_key)
    try:
        identity, record = next(iter(corpus.records.items()))
        if identity in validation_ids:
            raise ValueError("sample identity participates in fixed E1 validation")
        if len(record.supervision["command"]["action_boundaries"]) == 0:
            raise ValueError("sample has no supervised actions")
        pack_path = record.native_root / "record.pack"
        if not pack_path.is_file() or pack_path.stat().st_size == 0:
            raise ValueError("selected Native pack is absent")
        for view in corpus.images.entries[identity]:
            path = (corpus.images.root / view["locator"]).resolve()
            if (
                not path.is_relative_to(corpus.images.root)
                or not path.is_file()
                or path.stat().st_size == 0
            ):
                raise ValueError("canonical view is absent or escapes its sample")
        return {
            "sample_key": sample_key,
            "sample_dir": str(sample_dir),
            "group_id": root.name,
            "chunk_id": chunk_id,
            "variant_key": variant_key,
            "identity": list(identity),
            "physical_source": physical,
            "actions": len(record.supervision["command"]["action_boundaries"]),
            "pointer_targets": len(record.supervision["pointer_targets"]),
            "image_protocol": IMAGE_PRODUCER,
        }
    finally:
        corpus.close()


def build_selection(config_path, output_path, *, fixed_index_path=DEFAULT_FIXED_INDEX):
    config_path, output_path = Path(config_path).resolve(), Path(output_path).resolve()
    config = load(config_path)
    selection_config = config["selection"]
    fixed_index = load(fixed_index_path)
    validation_ids = {
        tuple(row["identity"])
        for row in fixed_index["records"]
        if row["phase"] == "heldout"
    }
    size = int(selection_config["distinct_train_records"])
    seed = selection_config["selection_seed"]
    groups, indexed = [], {}
    indexed_samples = 0
    for source in selection_config["source_groups"]:
        root = Path(source["root"]).resolve()
        group_path = root / "group.json"
        group = load(group_path)
        if (
            group.get("schema") != "cad-sample-group-v1"
            or group.get("group_id") != source["group_id"]
        ):
            raise ValueError(f"AOSS group index identity differs: {group_path}")
        samples_in_group = 0
        for chunk in group["chunks"]:
            for sample_key in chunk["samples"]:
                if sample_key in indexed:
                    raise ValueError(
                        f"sample key is listed more than once: {sample_key}"
                    )
                indexed[sample_key] = (root, chunk["id"])
                samples_in_group += 1
        indexed_samples += samples_in_group
        groups.append(
            {
                "group_id": group["group_id"],
                "root": str(root),
                "group_index": str(group_path),
                "group_index_sha256": sha(group_path),
                "indexed_samples": samples_in_group,
            }
        )

    ranked = sorted(
        indexed,
        key=lambda key: (hashlib.sha256((seed + "|" + key).encode()).hexdigest(), key),
    )
    selected, physical_seen, identity_seen = [], set(), set()
    skipped = Counter()
    for sample_key in ranked:
        root, chunk_id = indexed[sample_key]
        try:
            physical = parse_sample_key(sample_key)
            if physical["split"] != "train":
                skipped["non_train"] += 1
                continue
            physical_key = (physical["dataset"], physical["uuid"])
            if physical_key in physical_seen:
                skipped["duplicate_physical_cad"] += 1
                continue
            row = _sample_candidate(root, sample_key, chunk_id, validation_ids)
            identity = tuple(row["identity"])
            if identity in identity_seen:
                skipped["duplicate_b4_identity"] += 1
                continue
            physical_seen.add(physical_key)
            identity_seen.add(identity)
            selected.append(row)
            if len(selected) == size:
                break
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            skipped["not_usable_by_b4_reader"] += 1
    if len(selected) != size:
        raise RuntimeError(
            f"only {len(selected)}/{size} distinct usable Train records were found"
        )
    actions = sum(row["actions"] for row in selected)
    pointers = sum(row["pointer_targets"] for row in selected)
    accumulation = int(config["accumulation"])
    epochs = int(config["epochs"])
    budget = optimizer_budget(actions, accumulation, epochs)
    selection = {
        "schema": SELECTION_SCHEMA,
        "experiment": config["experiment"],
        "config_sha256": sha(config_path),
        "selection_seed": seed,
        "fixed_validation_identity_count": len(validation_ids),
        "fixed_validation_overlap_count": 0,
        "train512_subset_count": 0,
        "train512_subset_reason": "Train512 Arrow reader used the legacy test split; AOSS groups contain Arrow train rows",
        "source_groups": groups,
        "indexed_train_ready_samples": indexed_samples,
        "distinct_train_records": len(selected),
        "records": selected,
        "fit_record_identities": [
            row["identity"]
            for row in selected[: min(selection_config["fit_records"], size)]
        ],
        "actions_per_epoch": actions,
        "pointer_targets_per_epoch": pointers,
        "accumulation": accumulation,
        "epochs": epochs,
        "optimizer_updates_per_epoch": budget["updates_per_epoch"],
        "optimizer_updates_total": budget["total_updates"],
        "skipped_counts": dict(skipped),
        "training_image_protocol": IMAGE_PRODUCER,
    }
    validate_selection(selection, validation_ids=validation_ids, expected_records=size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(selection, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return selection


def ensure_selection(config_path, output_path, *, fixed_index_path=DEFAULT_FIXED_INDEX):
    output_path = Path(output_path)
    fixed = load(fixed_index_path)
    validation_ids = {
        tuple(row["identity"]) for row in fixed["records"] if row["phase"] == "heldout"
    }
    if output_path.exists():
        selection = load(output_path)
        validate_selection(selection, validation_ids=validation_ids)
        if selection["config_sha256"] != sha(config_path):
            raise ValueError(
                "frozen Train2K selection was prepared from a different configuration"
            )
        return selection
    return build_selection(config_path, output_path, fixed_index_path=fixed_index_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--fixed-index", type=Path, default=DEFAULT_FIXED_INDEX)
    args = parser.parse_args()
    selection = ensure_selection(
        args.config, args.selection, fixed_index_path=args.fixed_index
    )
    print(
        json.dumps(
            {
                "selection": str(args.selection),
                "records": selection["distinct_train_records"],
                "actions_per_epoch": selection["actions_per_epoch"],
                "optimizer_updates_total": selection["optimizer_updates_total"],
                "source_groups": [
                    {
                        "group_id": row["group_id"],
                        "indexed_samples": row["indexed_samples"],
                    }
                    for row in selection["source_groups"]
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
