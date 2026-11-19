#!/usr/bin/env python3
"""Read-only audit of existing packed Native V2; writes a separate provisional snapshot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from models.crs_pointercad.training import _record_values, _target_key
from models.crs_pointercad.brep_bridge import PreparedSnapshot, _key_dict
from models.crs_pointercad.contracts import ExecutionState, PointerType
from models.crs_pointercad.candidates import CandidateView


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def geometry_signature(value):
    # Conservative detectable equivalence: identical construction and coordinates,
    # ignoring display names and round-off below 1e-10. No OCC equivalence claim.
    if isinstance(value, dict):
        return {k: geometry_signature(v) for k, v in value.items() if k != "name"}
    if isinstance(value, list):
        return [geometry_signature(v) for v in value]
    return round(value, 10) if isinstance(value, float) else value


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(entry):
    return [
        entry[k]
        for k in ("dataset", "sample_id", "source_variant_id", "approved_variant_id")
    ]


def audit_record(
    entry, native_root: Path, corpus: Path, image_index: dict, *, verify_images=False
):
    key = identity(entry)
    record_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
    root = native_root / "records" / record_id
    meta_path, pack_path = root / "record.json", root / "record.pack"
    meta = json.loads(meta_path.read_text())
    if meta["identity"] != key or len(meta["steps"]) != entry["feature_count"]:
        raise ValueError("identity or action count mismatch")
    if [s["action_index"] for s in meta["steps"]] != list(
        range(entry["feature_count"])
    ):
        raise ValueError("causal step order mismatch")
    if meta["crs_sha256"] != digest(corpus / entry["crs_artifact"]):
        raise ValueError("frozen CRS hash mismatch")
    crs = json.loads((corpus / entry["crs_artifact"]).read_text())
    if canonical_hash(crs) != entry["trajectory_sha256"]:
        raise ValueError("CRS differs from authoritative frozen trajectory")
    certification = json.loads((corpus / entry["certification_artifact"]).read_text())
    if (
        certification.get("status") != "PASS"
        or certification.get("future_leakage_count") != 0
    ):
        raise ValueError("frozen causal certification mismatch")
    sup_path = corpus / entry["supervision_artifact"]
    if meta["supervision_sha256"] != digest(sup_path):
        raise ValueError("frozen supervision hash mismatch")
    supervision = json.loads(sup_path.read_text())
    if len(supervision["command"]["action_boundaries"]) != len(meta["steps"]):
        raise ValueError("action boundary count mismatch")
    if meta["pointer_targets"] != len(supervision["pointer_targets"]):
        raise ValueError("pointer count mismatch")
    for target in supervision["parameter_targets"]:
        if not math.isfinite(float(target["value"])):
            raise ValueError("nonfinite scalar target")
    for target in supervision["structured_record_targets"]:
        if (
            target.get("record_type") == "PLANE3"
            and target.get("field") == "mirror_plane"
        ):
            continue  # Known Mirror encoding mismatch; omitted from training and counted below.
        if not all(math.isfinite(v) for v in _record_values(target)):
            raise ValueError("nonfinite structured target")
    if meta["record_pack_bytes"] != pack_path.stat().st_size or meta[
        "record_pack_sha256"
    ] != digest(pack_path):
        raise ValueError("record pack hash or size mismatch")
    with ZipFile(pack_path) as pack:
        names = pack.namelist()
        if (
            len(names) != len(set(names))
            or len(names) != meta["record_pack_entries"]
            or pack.testzip() is not None
        ):
            raise ValueError("ZIP entry count or CRC mismatch")
        present = set(names)
        payload_keys = {}
        for member in sorted(
            name
            for name in names
            if name.startswith("payloads/") and name.endswith(".json")
        ):
            block = member.removesuffix(".json")
            payload = json.loads(pack.read(member))
            if pack.getinfo(block + ".npz").file_size > 64 << 20:
                raise ValueError("owner NPZ exceeds runtime decode bound")
            raw = pack.read(block + ".npz")
            with ZipFile(io.BytesIO(raw)) as nested:
                if sum(info.file_size for info in nested.infolist()) > 128 << 20:
                    raise ValueError("owner arrays exceed runtime cache bound")
            with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                for index, (name, shape) in enumerate(
                    (
                        ("face_features", (32, 32, 8)),
                        ("edge_features", (32, 12)),
                        ("loose_edge_features", (32, 12)),
                    )
                ):
                    array = arrays[name]
                    keys = payload["keys"][index]
                    if (
                        array.dtype != np.float32
                        or array.shape[1:] != shape
                        or len(array) != len(keys)
                    ):
                        raise ValueError("owner payload array/key mismatch")
                    if not np.isfinite(array).all():
                        raise ValueError("nonfinite owner array")
                    if any(key["owner"] != payload["owner"] for key in keys):
                        raise ValueError("owner CandidateKey mismatch")
            face_count = len(payload["keys"][0])
            if len(payload["face_adjacency"]) != len(payload["keys"][1]) or any(
                len(pair) != 2
                or any(not isinstance(i, int) or not 0 <= i < face_count for i in pair)
                for pair in payload["face_adjacency"]
            ):
                raise ValueError("owner adjacency mismatch")
            payload_keys[block.removeprefix("payloads/")] = payload["keys"]
        states = {}
        for step in meta["steps"]:
            action = step["action_index"]
            prefix = f"step-{action:06d}/"
            if (
                prefix + "state.json" not in present
                or prefix + "view.json" not in present
            ):
                raise ValueError("missing causal step")
            state = json.loads(pack.read(prefix + "state.json"))
            states[action] = state
            view = json.loads(pack.read(prefix + "view.json"))
            if (
                state["step_index"] != action
                or view.get("format") != "stage2a3-native-view-v2"
            ):
                raise ValueError("causal step schema mismatch")
            if [o["owner"] for o in view["owners"]] != state["active_bodies"] + state[
                "historical_bodies"
            ]:
                raise ValueError("owner order mismatch")
            for owner in view["owners"]:
                block = owner["block"]
                if (
                    len(block) != 8
                    or not block.isdecimal()
                    or f"payloads/{block}.json" not in present
                    or f"payloads/{block}.npz" not in present
                ):
                    raise ValueError("owner payload missing")
            for kind, count in step["candidate_counts"].items():
                if len(state["candidates"][kind]) != count:
                    raise ValueError(f"{kind} candidate count mismatch")
                keys = [
                    json.dumps(row["key"], sort_keys=True)
                    for row in state["candidates"][kind]
                ]
                if len(keys) != len(set(keys)):
                    raise ValueError(f"{kind} duplicate candidate")
            if set(state["active_bodies"]) & set(state["historical_bodies"]):
                raise ValueError("active/historical owner overlap")
            if {node["body_id"] for node in state["body_nodes"]} != set(
                state["active_bodies"] + state["historical_bodies"]
            ):
                raise ValueError("body node/owner mismatch")
            if any(
                node["creation_action_index"] >= action for node in state["body_nodes"]
            ):
                raise ValueError("future body leaked into causal state")
            face, edge = [], []
            for owner in view["owners"]:
                keys = payload_keys[owner["block"]]
                face.extend(keys[0])
                edge.extend(keys[1] + keys[2])
            for kind, keys in (("FACE", face), ("EDGE", edge)):
                state_keys = [row["key"] for row in state["candidates"][kind]]
                if {json.dumps(key, sort_keys=True) for key in keys} != {
                    json.dumps(key, sort_keys=True) for key in state_keys
                }:
                    raise ValueError(f"{kind} native candidate/owner key mismatch")
        views = {}
        model_banks = []
        for target in supervision["pointer_targets"]:
            bank = supervision["candidate_banks"][target["candidate_bank"]][
                "candidates"
            ]
            if (
                bank[target["target_index"]] != target["target_candidate"]
                or bank.count(target["target_candidate"]) != 1
            ):
                raise ValueError("supervision candidate bank mismatch")
            action = target["action_index"]
            state = states[action]
            if (
                sum(
                    c["key"] == target["target_candidate"]
                    for c in state["candidates"][target["ref_kind"]]
                )
                != 1
            ):
                raise ValueError("native candidate target mismatch")
            if action not in views:
                views[action] = CandidateView(
                    ExecutionState.from_runtime_snapshot(PreparedSnapshot(state))
                )
            actual = views[action].bank(
                PointerType("PTR_" + target["ref_kind"]),
                target.get("decoder_substate", {}),
            )
            keys = [
                _key_dict(item.external_key)
                if hasattr(item.external_key, "kind")
                else {"kind": target["ref_kind"], "owner": item.external_key.value}
                for item in actual
            ]
            try:
                target_index = actual.external_to_index(
                    _target_key(target["target_candidate"])
                )
            except KeyError as exc:
                raise ValueError(
                    "target absent from model legal candidate bank"
                ) from exc
            model_banks.append(
                {
                    "action_index": action,
                    "position": target["position"],
                    "kind": target["ref_kind"],
                    "size": len(keys),
                    "ordered_sha256": canonical_hash(keys),
                    "target_index": target_index,
                }
            )
    image = image_index.get(tuple(key))
    if (
        image is None
        or image["view_fields"] != [f"image_{i}" for i in range(8)]
        or image["dimensions"] != [256, 256]
    ):
        raise ValueError("eight-view image mapping mismatch")
    return {
        **meta,
        "record_json_sha256": digest(meta_path),
        "record_id": record_id,
        "model_candidate_banks": model_banks,
    }


def write_new(path: Path, value: str):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)


def receipt_rows(path: Path, entries, source_hashes):
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or rows[0] != {
        "format": "stage2-provisional-audit-journal-v1",
        **source_hashes,
    }:
        raise ValueError("audit journal provenance mismatch")
    if len(rows) - 1 > len(entries):
        raise ValueError("audit journal longer than selected frozen population")
    for index, row in enumerate(rows[1:]):
        if row["identity"] != identity(entries[index]):
            raise ValueError("audit journal record order mismatch")
    return rows[1:]


_WORKER = None


def init_worker(native, corpus, image_index_path, arrow_root):
    global _WORKER
    from models.crs_pointercad.images import Zero2CADArrowImageProvider

    images = json.loads(Path(image_index_path).read_text())
    _WORKER = (
        Path(native),
        Path(corpus),
        {tuple(row["corpus_identity"]): row for row in images["entries"]},
        Zero2CADArrowImageProvider(image_index_path, arrow_root),
    )


def audit_entry(entry, native=None, corpus=None, image_index=None, provider=None):
    if _WORKER is not None:
        native, corpus, image_index, provider = _WORKER
    key = identity(entry)
    try:
        row = audit_record(entry, native, corpus, image_index)
        views = provider.images_for(key)
        if len(views) != 8:
            raise ValueError("eight image decode mismatch")
        row["image_rgb_sha256"] = [
            hashlib.sha256(image.tobytes()).hexdigest() for image in views
        ]
        return {"identity": key, "status": "accepted", "entry": row}
    except Exception as exc:
        return {
            "identity": key,
            "status": "rejected",
            "reason": f"{type(exc).__name__}: {exc}",
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--image-index", type=Path, required=True)
    p.add_argument("--image-certification", type=Path, required=True)
    p.add_argument("--arrow-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    frozen_path = args.corpus / "manifest.json"
    frozen_sha = digest(frozen_path)
    import ijson

    with frozen_path.open("rb") as stream:
        frozen_format = next(ijson.items(stream, "format"))
    frozen = {"entries": []}
    with frozen_path.open("rb") as stream:
        for entry in ijson.items(stream, "entries.item", use_float=True):
            entry["trajectory_sha256"] = canonical_hash(entry["trajectory"])
            entry["geometry_signature_sha256"] = canonical_hash(
                geometry_signature(entry.pop("trajectory"))
            )
            frozen["entries"].append(entry)
    if frozen_format != "stage2-clean-validation-v1" or len(frozen["entries"]) != 9087:
        raise ValueError("unexpected frozen corpus")
    certification = json.loads(args.image_certification.read_text())
    if certification["frozen_manifest_sha256"] != frozen_sha or certification[
        "index_sha256"
    ] != digest(args.image_index):
        raise ValueError("image certification mismatch")
    images = json.loads(args.image_index.read_text())
    image_index = {tuple(row["corpus_identity"]): row for row in images["entries"]}
    from models.crs_pointercad.images import Zero2CADArrowImageProvider

    provider = Zero2CADArrowImageProvider(args.image_index, args.arrow_root)
    entries = frozen["entries"][: args.limit] if args.limit else frozen["entries"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "provisional_manifest.json"
    if manifest_path.exists():
        raise ValueError(
            "provisional snapshot is already frozen; use a new output directory"
        )
    source_hashes = {
        "frozen_manifest_sha256": frozen_sha,
        "image_index_sha256": digest(args.image_index),
        "image_certification_sha256": digest(args.image_certification),
    }
    journal = args.output / "audit_receipts.jsonl"
    receipts = receipt_rows(journal, entries, source_hashes)
    if not journal.exists():
        write_new(
            journal,
            json.dumps(
                {"format": "stage2-provisional-audit-journal-v1", **source_hashes},
                sort_keys=True,
            )
            + "\n",
        )

    def results():
        remaining = entries[len(receipts) :]
        if args.workers == 1:
            for entry in remaining:
                yield audit_entry(
                    entry, args.native, args.corpus, image_index, provider
                )
        else:
            if args.workers < 1 or args.workers > 4:
                raise ValueError("local audit workers must be 1-4")
            import multiprocessing as mp

            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=mp.get_context("spawn"),
                initializer=init_worker,
                initargs=(args.native, args.corpus, args.image_index, args.arrow_root),
            ) as pool:
                inflight = deque()
                source = iter(remaining)
                for _ in range(min(len(remaining), 2 * args.workers)):
                    inflight.append(pool.submit(audit_entry, next(source)))
                while inflight:
                    yield inflight.popleft().result()
                    next_entry = next(source, None)
                    if next_entry is not None:
                        inflight.append(pool.submit(audit_entry, next_entry))

    accepted_count = sum(row["status"] == "accepted" for row in receipts)
    rejected_count = len(receipts) - accepted_count
    with journal.open("a", encoding="utf-8") as stream:
        for number, receipt in enumerate(results(), len(receipts) + 1):
            receipts.append(receipt)
            accepted_count += receipt["status"] == "accepted"
            rejected_count += receipt["status"] == "rejected"
            stream.write(
                json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
            )
            stream.flush()
            if number % 25 == 0:
                os.fsync(stream.fileno())
            if number % 100 == 0:
                print(
                    json.dumps(
                        {
                            "checked": number,
                            "accepted": accepted_count,
                            "rejected": rejected_count,
                        }
                    ),
                    flush=True,
                )
        os.fsync(stream.fileno())
    accepted = [row["entry"] for row in receipts if row["status"] == "accepted"]
    rejected = [
        {"identity": row["identity"], "reason": row["reason"]}
        for row in receipts
        if row["status"] == "rejected"
    ]
    stats = {
        label: Counter()
        for label in (
            "frozen_ops",
            "accepted_ops",
            "rejected_ops",
            "pointer",
            "record",
            "scalar",
            "length",
            "frozen_length",
            "omitted",
            "bank_order",
            "bank_index_remap",
        )
    }
    for entry, receipt in zip(entries, receipts):
        stats["frozen_ops"].update(entry["feature_kind_sequence"])
        stats["frozen_length"][str(entry["feature_count"])] += 1
        if receipt["status"] == "accepted":
            stats["accepted_ops"].update(entry["feature_kind_sequence"])
            stats["length"][str(entry["feature_count"])] += 1
            sup = json.loads((args.corpus / entry["supervision_artifact"]).read_text())
            stats["pointer"].update(t["ref_kind"] for t in sup["pointer_targets"])
            for target, bank in zip(
                sup["pointer_targets"], receipt["entry"]["model_candidate_banks"]
            ):
                frozen_bank = sup["candidate_banks"][target["candidate_bank"]][
                    "candidates"
                ]
                normalized = [
                    {
                        k: v
                        for k, v in key.items()
                        if k != "local_index" or target["ref_kind"] in {"FACE", "EDGE"}
                    }
                    for key in frozen_bank
                ]
                status = (
                    "exact"
                    if canonical_hash(normalized) == bank["ordered_sha256"]
                    else "different_size"
                    if len(normalized) != bank["size"]
                    else "different_order_or_membership"
                )
                stats["bank_order"][f"{target['ref_kind']}:{status}"] += 1
                if target["target_index"] != bank["target_index"]:
                    stats["bank_index_remap"][target["ref_kind"]] += 1
            stats["record"].update(
                t["record_type"] for t in sup["structured_record_targets"]
            )
            stats["scalar"].update(
                t.get("slot", "unknown") for t in sup["parameter_targets"]
            )
            stats["omitted"]["Mirror PLANE3/mirror_plane"] += sum(
                t.get("record_type") == "PLANE3" and t.get("field") == "mirror_plane"
                for t in sup["structured_record_targets"]
            )
        else:
            stats["rejected_ops"].update(entry["feature_kind_sequence"])
    provisional = {
        "format": "stage2a3-native-input-v2-provisional-v1",
        "frozen_manifest_sha256": frozen_sha,
        "native_record_root": str(args.native.resolve()),
        "image_index_sha256": digest(args.image_index),
        "image_certification_sha256": digest(args.image_certification),
        "image_arrow_shards_sha256": {
            path.name: digest(path)
            for path in sorted((args.arrow_root / "test").glob("*.arrow"))
        },
        "entries": accepted,
    }
    write_new(
        manifest_path, json.dumps(provisional, sort_keys=True, separators=(",", ":"))
    )
    # Connected components prevent original, source-identical and trajectory-identical variants crossing splits.
    parent = list(range(len(frozen["entries"])))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    seen = {}
    for i, entry in enumerate(frozen["entries"]):
        provenance = entry.get("provenance", {})
        signatures = [
            ("sample", entry["dataset"], entry["sample_id"]),
            ("source", provenance.get("source_sha256")),
            ("trajectory", entry["trajectory_sha256"]),
            ("construction_geometry", entry["geometry_signature_sha256"]),
        ]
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
    full_components = defaultdict(list)
    for i, entry in enumerate(frozen["entries"]):
        full_components[find(i)].append(identity(entry))
    for root, group in components.items():
        full_group = sorted(full_components[root])
        bucket = (
            int(
                hashlib.sha256(
                    json.dumps(full_group, sort_keys=True).encode()
                ).hexdigest(),
                16,
            )
            % 10
        )
        (validation if bucket == 0 else train).extend(group)
    train.sort()
    validation.sort()
    split = {
        "format": "stage2-provisional-grouped-split-v1",
        "seed": 20261012,
        "group_signatures": [
            "dataset/sample_id",
            "source_sha256",
            "canonical_trajectory_sha256",
            "rounded_construction_geometry_sha256",
        ],
        "group_universe": "entire frozen 9087; group IDs independent of admission",
        "train": train,
        "validation": validation,
    }
    split_path = args.output / "split_manifest.json"
    write_new(split_path, json.dumps(split, sort_keys=True, separators=(",", ":")))
    write_new(
        args.output / "rejected.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rejected),
    )
    accepted_by_id = {tuple(row["identity"]): row for row in accepted}
    disk_ids = {
        path.name for path in (args.native / "records").iterdir() if path.is_dir()
    }
    frozen_ids = {
        hashlib.sha256(json.dumps(identity(entry)).encode()).hexdigest()[:20]
        for entry in frozen["entries"]
    }
    write_new(
        args.output / "audit.json",
        json.dumps(
            {
                "accepted": len(accepted),
                "rejected": len(rejected),
                "manifest_sha256": digest(manifest_path),
                "split_sha256": digest(split_path),
                "train_records": len(train),
                "validation_records": len(validation),
                "accepted_action_examples": sum(len(row["steps"]) for row in accepted),
                "train_action_examples": sum(
                    len(accepted_by_id[tuple(key)]["steps"]) for key in train
                ),
                "validation_action_examples": sum(
                    len(accepted_by_id[tuple(key)]["steps"]) for key in validation
                ),
                "frozen_action_examples": sum(
                    entry["feature_count"] for entry in frozen["entries"]
                ),
                "native_disk_record_directories": len(disk_ids),
                "unmatched_native_record_directories": sorted(disk_ids - frozen_ids),
                "audit_receipts_sha256": digest(journal),
                "audit_script_sha256": digest(Path(__file__)),
                "rejection_reasons": dict(
                    Counter(row["reason"].split(":", 1)[0] for row in rejected)
                ),
                "stats": {k: dict(v) for k, v in stats.items()},
            },
            indent=2,
            sort_keys=True,
        ),
    )
    print(
        json.dumps(
            {
                "accepted": len(accepted),
                "rejected": len(rejected),
                "manifest_sha256": digest(manifest_path),
            }
        )
    )


if __name__ == "__main__":
    main()
