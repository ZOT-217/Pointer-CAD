"""Fixed split and certified B3 shard access for the B4 scale-up."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "config/pointer_v05_scaleup/index.json"
SELECTION = ROOT / "config/pointer_v05_scaleup/selection.json"
CORPUS = Path("/mnt/afs/L202500475/cadquery2crs-native-v2-certified-9k")
B3_SOURCE = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-pointer-v02"
)
IMAGE_INDEX = ROOT / "config/stage2_expanded9k_zero2cad_arrow_index.json"
IMAGE_CERTIFICATION = (
    ROOT
    / "docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json"
)
ARROW = Path("/mnt/afs/L202500475/outputs/data/sources/huggingface/Zero-To-CAD-100k")
MODEL = Path(
    os.environ.get(
        "B4_V06_MODEL_DIR",
        "/mnt/afs/L202500475/outputs/model/base/Qwen2.5-VL-3B-Instruct",
    )
)
VERIFIER = Path("/root/miniconda/envs/cadquery2crs/bin/python")


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_index():
    index, selection = load(INDEX), load(SELECTION)
    if (
        index["schema"] != "pointer-v05-b4-scaleup-index-v1"
        or len(index["records"]) != 640
    ):
        raise ValueError("B3 scale-up index is incomplete")
    if index["selection_sha256"] != sha(SELECTION) or index[
        "image_index_sha256"
    ] != sha(IMAGE_INDEX):
        raise ValueError("selection or image index changed")
    if (
        index["source_native_manifest_sha256"]
        != selection["source_native_manifest_sha256"]
    ):
        raise ValueError("Native release snapshot differs")
    ids = [tuple(row["identity"][:2]) for row in index["records"]]
    if len(set(ids)) != 640:
        raise ValueError("original CAD identity overlap")
    counts = Counter(row["phase"] for row in index["records"])
    if counts != {"pilot128": 128, "train512": 384, "heldout": 128}:
        raise ValueError(f"incorrect split: {counts}")
    selected = {row["record_id"]: row for row in selection["records"]}
    if set(selected) != {row["record_id"] for row in index["records"]} or any(
        tuple(row["identity"]) != tuple(selected[row["record_id"]]["identity"])
        or row["split"] != selected[row["record_id"]]["split"]
        or row["phase"] != selected[row["record_id"]]["phase"]
        for row in index["records"]
    ):
        raise ValueError("B3 index selection identity/split differs")
    for shard in index["shards"]:
        if sha(Path(shard["release"]) / "manifest.json") != shard["manifest_sha256"]:
            raise ValueError(f"B3 shard changed: {shard['release']}")
    return index


class ShardedCorpus:
    def __init__(self, index, record_ids, output, *, read_only=False):
        from models.crs_pointercad import CertifiedPointerV05Corpus

        self.index = index
        self.by_key = {tuple(row["identity"]): row for row in index["records"]}
        needed = {self.by_key[key]["shard"] for key in record_ids}
        self.shards = {}
        self.records = {}
        shared_images = None
        for i in sorted(needed):
            shard = index["shards"][i]
            self.shards[i] = CertifiedPointerV05Corpus(
                shard["release"],
                corpus_root=CORPUS,
                anchors=shard["anchors"],
                b3_source=B3_SOURCE,
                verifier_python=VERIFIER,
                verification_output=Path(output)
                / "verification"
                / f"shard-{i:02d}.json",
                image_index=IMAGE_INDEX,
                arrow_root=ARROW,
                image_certification=IMAGE_CERTIFICATION,
                accepted_b3_commit=index["b3_commit"],
                use_published_overlay=True,
                write_verification_copy=not read_only,
            )
            if shared_images is None:
                shared_images = self.shards[i].images
            else:
                self.shards[i].images = shared_images
            self.records.update(self.shards[i].records)
        self.images = shared_images

    def state_for(self, key, action):
        return self.shards[self.by_key[tuple(key)]["shard"]].state_for(key, action)

    def collate_record(self, key, collator):
        return self.shards[self.by_key[tuple(key)]["shard"]].collate_record(
            key, collator
        )

    def close(self):
        for shard in self.shards.values():
            shard.close()


def stage_records(index, stage):
    if stage == "microfit":
        micro = load(ROOT / "config/pointer_v05_scaleup/microfit.json")
        return {tuple(row["identity"]) for row in micro["actions"]}
    if stage == "pilot128":
        return {
            tuple(row["identity"])
            for row in index["records"]
            if row["phase"] == "pilot128"
        }
    if stage == "train512":
        return {
            tuple(row["identity"])
            for row in index["records"]
            if row["split"] == "train"
        }
    raise ValueError(stage)
