#!/usr/bin/env python3
"""Read-only audit of existing packed Native V2; writes a separate provisional snapshot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile
import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(entry):
    return [entry[k] for k in ("dataset", "sample_id", "source_variant_id", "approved_variant_id")]


def audit_record(entry, native_root: Path, corpus: Path, image_index: dict, *, verify_images=False):
    key = identity(entry)
    record_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
    root = native_root / "records" / record_id
    meta_path, pack_path = root / "record.json", root / "record.pack"
    meta = json.loads(meta_path.read_text())
    if meta["identity"] != key or len(meta["steps"]) != entry["feature_count"]:
        raise ValueError("identity or action count mismatch")
    if [s["action_index"] for s in meta["steps"]] != list(range(entry["feature_count"])):
        raise ValueError("causal step order mismatch")
    if meta["crs_sha256"] != digest(corpus / entry["crs_artifact"]):
        raise ValueError("frozen CRS hash mismatch")
    sup_path = corpus / entry["supervision_artifact"]
    if meta["supervision_sha256"] != digest(sup_path):
        raise ValueError("frozen supervision hash mismatch")
    supervision = json.loads(sup_path.read_text())
    if len(supervision["command"]["action_boundaries"]) != len(meta["steps"]):
        raise ValueError("action boundary count mismatch")
    if meta["pointer_targets"] != len(supervision["pointer_targets"]):
        raise ValueError("pointer count mismatch")
    if meta["record_pack_bytes"] != pack_path.stat().st_size or meta["record_pack_sha256"] != digest(pack_path):
        raise ValueError("record pack hash or size mismatch")
    with ZipFile(pack_path) as pack:
        names = pack.namelist()
        if len(names) != len(set(names)) or len(names) != meta["record_pack_entries"] or pack.testzip() is not None:
            raise ValueError("ZIP entry count or CRC mismatch")
        present = set(names)
        for member in sorted(name for name in names if name.startswith("payloads/") and name.endswith(".json")):
            block = member.removesuffix(".json")
            payload = json.loads(pack.read(member))
            with np.load(io.BytesIO(pack.read(block + ".npz")), allow_pickle=False) as arrays:
                for index, (name, shape) in enumerate((("face_features", (32, 32, 8)),
                                                       ("edge_features", (32, 12)),
                                                       ("loose_edge_features", (32, 12)))):
                    array = arrays[name]
                    keys = payload["keys"][index]
                    if array.dtype != np.float32 or array.shape[1:] != shape or len(array) != len(keys):
                        raise ValueError("owner payload array/key mismatch")
                    if any(key["owner"] != payload["owner"] for key in keys):
                        raise ValueError("owner CandidateKey mismatch")
        for step in meta["steps"]:
            action = step["action_index"]
            prefix = f"step-{action:06d}/"
            if prefix + "state.json" not in present or prefix + "view.json" not in present:
                raise ValueError("missing causal step")
            state = json.loads(pack.read(prefix + "state.json"))
            view = json.loads(pack.read(prefix + "view.json"))
            if state["step_index"] != action or view.get("format") != "stage2a3-native-view-v2":
                raise ValueError("causal step schema mismatch")
            if [o["owner"] for o in view["owners"]] != state["active_bodies"] + state["historical_bodies"]:
                raise ValueError("owner order mismatch")
            for owner in view["owners"]:
                block = owner["block"]
                if len(block) != 8 or not block.isdecimal() or f"payloads/{block}.json" not in present or f"payloads/{block}.npz" not in present:
                    raise ValueError("owner payload missing")
            for kind, count in step["candidate_counts"].items():
                if len(state["candidates"][kind]) != count:
                    raise ValueError(f"{kind} candidate count mismatch")
        for target in supervision["pointer_targets"]:
            bank = supervision["candidate_banks"][target["candidate_bank"]]["candidates"]
            if bank[target["target_index"]] != target["target_candidate"] or bank.count(target["target_candidate"]) != 1:
                raise ValueError("supervision candidate bank mismatch")
            action = target["action_index"]
            state = json.loads(pack.read(f"step-{action:06d}/state.json"))
            if sum(c["key"] == target["target_candidate"] for c in state["candidates"][target["ref_kind"]]) != 1:
                raise ValueError("native candidate target mismatch")
    image = image_index.get(tuple(key))
    if image is None or image["view_fields"] != [f"image_{i}" for i in range(8)] or image["dimensions"] != [256, 256]:
        raise ValueError("eight-view image mapping mismatch")
    return {**meta, "record_json_sha256": digest(meta_path), "record_id": record_id}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--image-index", type=Path, required=True)
    p.add_argument("--image-certification", type=Path, required=True)
    p.add_argument("--arrow-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    frozen_path = args.corpus / "manifest.json"
    frozen_sha = digest(frozen_path)
    frozen = json.loads(frozen_path.read_text())
    if frozen.get("format") != "stage2-clean-validation-v1" or len(frozen["entries"]) != 9087:
        raise ValueError("unexpected frozen corpus")
    certification = json.loads(args.image_certification.read_text())
    if certification["frozen_manifest_sha256"] != frozen_sha or certification["index_sha256"] != digest(args.image_index):
        raise ValueError("image certification mismatch")
    images = json.loads(args.image_index.read_text())
    image_index = {tuple(row["corpus_identity"]): row for row in images["entries"]}
    from models.crs_pointercad.images import Zero2CADArrowImageProvider
    provider = Zero2CADArrowImageProvider(args.image_index, args.arrow_root)
    accepted, rejected = [], []
    stats = {label: Counter() for label in ("frozen_ops", "accepted_ops", "rejected_ops", "pointer", "record", "length")}
    entries = frozen["entries"][:args.limit] if args.limit else frozen["entries"]
    for number, entry in enumerate(entries, 1):
        key = identity(entry)
        stats["frozen_ops"].update(entry["feature_kind_sequence"])
        try:
            row = audit_record(entry, args.native, args.corpus, image_index)
            views = provider.images_for(key)
            if len(views) != 8:
                raise ValueError("eight image decode mismatch")
            accepted.append(row)
            stats["accepted_ops"].update(entry["feature_kind_sequence"])
            stats["length"][str(entry["feature_count"])] += 1
            sup = json.loads((args.corpus / entry["supervision_artifact"]).read_text())
            stats["pointer"].update(t["ref_kind"] for t in sup["pointer_targets"])
            stats["record"].update(t["record_type"] for t in sup["structured_record_targets"])
        except Exception as exc:
            rejected.append({"identity": key, "reason": f"{type(exc).__name__}: {exc}"})
            stats["rejected_ops"].update(entry["feature_kind_sequence"])
        if number % 100 == 0:
            print(json.dumps({"checked": number, "accepted": len(accepted), "rejected": len(rejected)}), flush=True)
    provisional = {"format": "stage2a3-native-input-v2-provisional-v1", "frozen_manifest_sha256": frozen_sha,
                   "native_record_root": str(args.native.resolve()),
                   "image_index_sha256": digest(args.image_index), "image_certification_sha256": digest(args.image_certification),
                   "entries": accepted}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "provisional_manifest.json"
    manifest_path.write_text(json.dumps(provisional, sort_keys=True, separators=(",", ":")))
    # Connected components prevent original, source-identical and trajectory-identical variants crossing splits.
    parent = list(range(len(entries)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(i)] = find(j)
    seen = {}
    for i, entry in enumerate(entries):
        provenance = entry.get("provenance", {})
        signatures = [("sample", entry["dataset"], entry["sample_id"]),
                      ("source", provenance.get("source_sha256")),
                      ("trajectory", hashlib.sha256(json.dumps(entry["trajectory"], sort_keys=True,
                                                      separators=(",", ":")).encode()).hexdigest())]
        for signature in signatures:
            if signature[-1] is None:
                continue
            if signature in seen:
                union(i, seen[signature])
            else:
                seen[signature] = i
    accepted_ids = {tuple(row["identity"]) for row in accepted}
    components = defaultdict(list)
    for i, entry in enumerate(entries):
        key = tuple(identity(entry))
        if key in accepted_ids:
            components[find(i)].append(key)
    train, validation = [], []
    for group in components.values():
        bucket = int(hashlib.sha256(repr(sorted(group)).encode()).hexdigest(), 16) % 10
        (validation if bucket == 0 else train).extend(group)
    train.sort(); validation.sort()
    split = {"format": "stage2-provisional-grouped-split-v1", "seed": 20261012,
             "group_signatures": ["dataset/sample_id", "source_sha256", "canonical_trajectory_sha256"],
             "train": train, "validation": validation}
    split_path = args.output / "split_manifest.json"
    split_path.write_text(json.dumps(split, sort_keys=True, separators=(",", ":")))
    (args.output / "rejected.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rejected))
    (args.output / "audit.json").write_text(json.dumps({"accepted": len(accepted), "rejected": len(rejected),
        "manifest_sha256": digest(manifest_path), "split_sha256": digest(split_path),
        "train_records": len(train), "validation_records": len(validation),
        "stats": {k: dict(v) for k, v in stats.items()}}, indent=2, sort_keys=True))
    print(json.dumps({"accepted": len(accepted), "rejected": len(rejected), "manifest_sha256": digest(manifest_path)}))


if __name__ == "__main__":
    main()
