#!/usr/bin/env python3
"""Prepare a separate, metadata-only Train8K continuation after the observed bugs.

Original checkpoints/logs are preserved. This command performs no GPU work.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch

from scripts.pointer_v05_ddp import _exact


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = Path("/mnt/afs/L202500475/experiment/pointer-v06-b4-train8k-20261025")
BASE = "0e470d2e1f96e93e60439f9496dd197c1b2e4016"
PATCHED = {
    "scripts/pointer_v05_ddp.py",
    "scripts/train_pointer_v06_ddp.py",
    "models/brep_embed.py",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(checkpoint, output):
    checkpoint, output = checkpoint.resolve(), output.resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if (saved["global_step"], saved["cursor"], saved["epoch"]) != (5000, 40000, 0):
        raise ValueError("this recovery is for Train8K step 5000 / cursor 40000 only")
    metadata = saved["metadata"]
    if (
        metadata["stage"] != "train8k"
        or metadata["max_steps"] != 44548
        or metadata["world_size"] != 2
    ):
        raise ValueError("checkpoint is not the prepared two-rank Train8K run")
    before = metadata["source_sha256"]
    after = {}
    for name in before.keys() | {"models/brep_embed.py"}:
        original = subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)
        if name in before and before[name] != digest(original):
            raise ValueError(
                f"checkpoint source differs from the known original: {name}"
            )
        current = (ROOT / name).read_bytes()
        if current != original and name not in PATCHED:
            raise ValueError(f"unexpected training source change: {name}")
        after[name] = digest(current)
    if {name for name in before if before[name] != after[name]} != PATCHED - {
        "models/brep_embed.py"
    }:
        raise ValueError("expected recovery fixes are absent or have changed scope")
    if digest((ROOT / "models/brep_embed.py").read_bytes()) == digest(
        subprocess.check_output(
            ["git", "show", f"{BASE}:models/brep_embed.py"], cwd=ROOT
        )
    ):
        raise ValueError("face-only BRep fix is absent")

    # Retain exactly the log prefix belonging to the saved optimizer boundary.
    lines = []
    for line in (checkpoint.parent / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        lines.append(line)
        if row.get("phase") == "checkpoint" and row.get("global_step") == 5000:
            break
    else:
        raise ValueError("original metrics do not contain the saved checkpoint event")
    steps = [
        json.loads(line)["global_step"]
        for line in lines
        if json.loads(line).get("phase") == "optimizer"
    ]
    if steps != list(range(1, 5001)):
        raise ValueError("original metrics prefix does not cover steps 1–5000 exactly")

    migrated = dict(saved)
    migrated["metadata"] = deepcopy(metadata)
    migrated["metadata"]["source_sha256"] = after
    output.mkdir(parents=True, exist_ok=False)
    destination = output / checkpoint.name
    temporary = destination.with_suffix(".tmp")
    torch.save(migrated, temporary)
    temporary.replace(destination)
    reloaded = torch.load(
        destination, map_location="cpu", weights_only=False, mmap=True
    )
    # Verify every serialized payload, including optimizer and per-rank RNG,
    # against the original; only the source provenance map may differ.
    for name in saved:
        if name != "metadata" and not _exact(saved[name], reloaded[name]):
            raise ValueError(f"recovery payload changed: {name}")
    original_metadata = deepcopy(reloaded["metadata"])
    original_metadata["source_sha256"] = before
    if original_metadata != metadata:
        raise ValueError("non-source checkpoint metadata changed")
    (output / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    for report in checkpoint.parent.glob("fixed-eval-step-*.json"):
        if int(report.stem.rsplit("-", 1)[1]) <= 5000:
            shutil.copy2(report, output / report.name)
    report = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "original_checkpoint": str(checkpoint),
        "recovery_checkpoint": str(destination),
        "original_logs": str(checkpoint.parent / "logs"),
        "baseline_commit": BASE,
        "global_step": 5000,
        "epoch": 0,
        "cursor": 40000,
        "changes": "source provenance only; tensors, optimizer, scheduler, RNG and cursor EXACT",
        "source_sha256_before": before,
        "source_sha256_after": after,
        "historical_evaluation": "copied unchanged; reports retain original checkpoint provenance",
        "discarded_unsaved_optimizer_rows": "original steps 5001–5240 remain in the original log",
    }
    (output / "recovery-provenance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=EXPERIMENT
        / "training/train8k-ddp2-owner-state-context/step-00005000.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT
        / "training-recovery-20261026/train8k-ddp2-owner-state-context",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.checkpoint, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
