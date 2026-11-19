#!/usr/bin/env python3
"""Read-only fail-closed gate for manual provisional ACP allocation commands."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


def source_matches_current(metadata):
    root = Path(__file__).resolve().parents[1]
    expected = metadata.get("source_sha256", {})
    required = (
        "scripts/train_provisional_v2_vlm.py",
        "models/crs_pointercad/model.py",
        "models/crs_pointercad/encoders.py",
    )
    return all(
        name in expected and expected[name] == sha(root / name) for name in required
    )


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("A", "B", "C"), required=True)
    parser.add_argument("--provisional", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--image-index", type=Path, required=True)
    parser.add_argument("--gate-b-report", type=Path)
    parser.add_argument("--gate-a-checkpoint", type=Path)
    parser.add_argument("--gate-a-verification", type=Path)
    parser.add_argument("--resume-evidence", type=Path)
    parser.add_argument("--extreme-profile", type=Path)
    args = parser.parse_args()
    print(
        json.dumps({"phase": "snapshot_gate", "status": "START", "stage": args.stage}),
        flush=True,
    )
    root = args.provisional
    paths = {
        name: root / name
        for name in ("provisional_manifest.json", "split_manifest.json", "audit.json")
    }
    documents = {name: json.loads(path.read_text()) for name, path in paths.items()}
    manifest = documents["provisional_manifest.json"]
    split = documents["split_manifest.json"]
    audit = documents["audit.json"]
    if (
        manifest.get("format") != "stage2a3-native-input-v2-provisional-v1"
        or split.get("format") != "stage2-provisional-grouped-split-v1"
    ):
        raise ValueError("not a frozen provisional V2 snapshot")
    if (
        audit["manifest_sha256"] != sha(paths["provisional_manifest.json"])
        or audit["split_sha256"] != sha(paths["split_manifest.json"])
        or manifest["frozen_manifest_sha256"] != sha(args.corpus / "manifest.json")
        or manifest["image_index_sha256"] != sha(args.image_index)
    ):
        raise ValueError("snapshot, frozen corpus or image index hash changed")
    accepted = {tuple(entry["identity"]) for entry in manifest["entries"]}
    train, validation = (
        {tuple(key) for key in split[part]} for part in ("train", "validation")
    )
    if (
        train & validation
        or train | validation != accepted
        or not train
        or not validation
    ):
        raise ValueError("grouped split does not partition admitted records")
    if (
        audit["accepted"] != len(accepted)
        or audit["train_records"] != len(train)
        or audit["validation_records"] != len(validation)
        or audit["accepted_action_examples"]
        != sum(len(entry["steps"]) for entry in manifest["entries"])
    ):
        raise ValueError("snapshot audit counts disagree")
    if args.stage == "C":
        if args.gate_b_report is None:
            raise ValueError("Stage C requires a passing heldout Gate B report")
        gate = json.loads(args.gate_b_report.read_text())
        if (
            gate.get("verdict") != "PASS"
            or gate.get("split_sha256") != audit["split_sha256"]
            or gate.get("manifest_sha256") != audit["manifest_sha256"]
        ):
            raise ValueError(
                "Gate B report does not authorize this exact split and snapshot"
            )
        if args.extreme_profile is None:
            raise ValueError(
                "Stage C requires the maximum B-Rep action profile on full H100"
            )
        extreme = json.loads(args.extreme_profile.read_text())
        if (
            extreme.get("status") != "PASS"
            or extreme.get("manifest_sha256") != audit["manifest_sha256"]
            or extreme.get("gpu_bytes", 0) < 70 << 30
            or not extreme.get("backward_completed")
            or not any(
                row.get("face_rows", 0) >= 4856 and row.get("edge_rows", 0) >= 11698
                for row in extreme.get("results", ())
            )
        ):
            raise ValueError("Stage C extreme geometry/full H100 profile is incomplete")
    if args.stage == "B":
        if args.gate_a_checkpoint is None:
            raise ValueError("Stage B requires the completed 2-GPU Stage A checkpoint")
        import torch

        checkpoint = torch.load(
            args.gate_a_checkpoint, map_location="cpu", weights_only=False
        )
        meta = checkpoint["metadata"]
        if (
            checkpoint.get("global_step", 0) < 2
            or meta["world_size"] != 2
            or meta["v2_manifest_sha256"] != audit["manifest_sha256"]
            or meta["split_sha256"] != audit["split_sha256"]
        ):
            raise ValueError(
                "Stage A checkpoint does not match this snapshot or 2-GPU smoke"
            )
        if not source_matches_current(meta):
            raise ValueError(
                "Stage A checkpoint predates the current VLM encoder/trainer; repeat Stage A and resume verification"
            )
        for path in (args.gate_a_verification, args.resume_evidence):
            if path is None:
                raise ValueError(
                    "Stage B requires 2-GPU A checkpoint reload and resume evidence"
                )
            evidence = json.loads(path.read_text())
            if (
                evidence.get("status") != "PASS"
                or evidence.get("world_size") != 2
                or evidence.get("manifest_sha256") != audit["manifest_sha256"]
                or evidence.get("split_sha256") != audit["split_sha256"]
            ):
                raise ValueError("Stage A evidence does not match the 2-GPU snapshot")
    print(
        json.dumps(
            {
                "status": "PASS",
                "phase": "snapshot_gate",
                "stage": args.stage,
                "accepted_records": len(accepted),
                "train_records": len(train),
                "validation_records": len(validation),
                "supervised_action_examples": audit["accepted_action_examples"],
                "split_sha256": audit["split_sha256"],
                "seconds": time.perf_counter() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
