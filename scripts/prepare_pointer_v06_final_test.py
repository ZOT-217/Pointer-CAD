#!/usr/bin/env python3
"""Lock a checkpoint from Internal Dev, then bind existing Job C final-Test assets.

No GPU work, data production, geometry replay, or changes to training manifests.
Test target files are read only by the explicit bind command, after checkpoint lock.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from scripts.prepare_pointer_v06_train500k_actions import (
    EXPERIMENT,
    EXPERIMENTS,
    ROOT,
    load,
    sha,
    write_frozen,
)


def latest_rows(path):
    result = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            result[row["source_id"]] = row
    return result


def lock_checkpoint(args):
    config = load(ROOT / "config/pointer_v06_train500k_actions.json")
    run = Path(config["output"])
    choices = []
    for step in [config["updates_per_epoch"], config["expected_optimizer_updates"]]:
        path = run / f"internal-dev-step-{step:08d}-records-512.json"
        report = load(path)
        if (
            report.get("evaluation_split") != "internal_dev"
            or report.get("internal_dev_records") != 512
            or report.get("global_step") != step
            or report.get("selection_sha256") != config["selection_sha256"]
            or report.get("full_internal_dev") is not True
        ):
            raise ValueError(
                f"not the required full Internal Dev epoch-end report: {path}"
            )
        loss = report["evaluation"]["mean_action_loss"]
        if not math.isfinite(loss):
            raise ValueError(f"non-finite Internal Dev loss: {path}")
        checkpoint = run / f"step-{step:08d}.pt"
        if Path(report["checkpoint"]).resolve() != checkpoint:
            raise ValueError("report checkpoint mismatch")
        choices.append(
            {
                "step": step,
                "dev_loss": loss,
                "report": str(path),
                "report_sha256": sha(path),
                "checkpoint": str(checkpoint),
            }
        )
    chosen = min(choices, key=lambda row: (row["dev_loss"], row["step"]))
    lock = {
        "schema": "pointer-v06-final-test-checkpoint-lock-v1",
        "training_selection_sha256": config["selection_sha256"],
        "selection_policy": "minimum full Internal Dev loss at two epoch ends; ties choose earlier; E1 and Test not used",
        "candidates": choices,
        "chosen": chosen,
        "checkpoint_sha256": sha(chosen["checkpoint"]),
        "test_reference_sha256": sha(EXPERIMENT / "data/test-reference.json"),
    }
    write_frozen(args.lock, lock)
    print(json.dumps({"locked": str(args.lock), **chosen}))


def bind_test(args):
    locked = load(args.lock)
    reference_path = EXPERIMENT / "data/test-reference.json"
    reference = load(reference_path)
    selection_path = EXPERIMENT / "data/selection.json"
    if (
        locked.get("schema") != "pointer-v06-final-test-checkpoint-lock-v1"
        or locked["training_selection_sha256"] != sha(selection_path)
        or locked["test_reference_sha256"] != sha(reference_path)
        or locked["checkpoint_sha256"] != sha(locked["chosen"]["checkpoint"])
    ):
        raise ValueError("checkpoint or frozen source reference changed since lock")
    job = Path(reference["job_c_root"])
    delivery = latest_rows(job / "delivery.jsonl")
    records = []
    unavailable = []
    for source in reference["records"]:
        sid = source["source_id"]
        published = delivery.get(sid, {})
        if published.get("status") != "ok":
            unavailable.append(
                {
                    "source_id": sid,
                    "uuid": source["uuid"],
                    "reason": published.get("reason", "not_delivered"),
                }
            )
            continue
        sample_dir = Path(published["sample_dir"])
        sample = load(sample_dir / "sample.json")
        phys = sample["physical_source"]
        if (
            phys["split"] != "test"
            or phys["row_index"] != sid
            or phys["uuid"] != source["uuid"]
        ):
            raise ValueError(
                "Job C source identity differs from reserved official Test UUID"
            )
        if not sample["status"].get("evaluation_ready") or not sample["status"].get(
            "bplus_ready"
        ):
            raise ValueError("published Test package is not evaluation/B+ ready")
        variant = sample["variants"]["000-v000"]
        paths = variant["paths"]
        overlay_path = sample_dir / paths["pointer_v06"]
        overlay = load(overlay_path)
        sup = overlay["supervision"]
        ev = overlay["evidence"]
        if (
            sup["supervision_version"] != "0.6-causal-generative"
            or ev["anchor"]["identity"] != variant["corpus_identity"]
        ):
            raise ValueError("published Test B+ version or identity differs")
        records.append(
            {
                "identity": variant["corpus_identity"],
                "sample_key": sample["sample_key"],
                "physical_source": phys,
                "overlay": str(overlay_path.relative_to(EXPERIMENTS)),
                "native_record": str(sample_dir / paths["native"]["record.json"]),
                "record_pack_sha256": variant["producer_hashes"]["record_pack_sha256"],
                "crs_sha256": variant["producer_hashes"]["crs_sha256"],
                "execution_id": variant["execution_id"],
                "image_source": "canonical_render",
                "image_manifest": str(
                    sample_dir / sample["modalities"]["images"]["b4_manifest"]
                ),
                "actions": len(sup["command"]["action_boundaries"]),
                "pointers": len(sup["pointer_targets"]),
            }
        )
    if unavailable and not args.allow_unavailable:
        raise ValueError(
            f"{len(unavailable)}/{len(reference['records'])} reserved Test packages unavailable; training is unaffected. "
            "Wait for Job C, or explicitly accept a report with the unavailable-source denominator."
        )
    if not records:
        raise ValueError("no reserved Test packages ready")
    document = {
        "schema": "pointer-v06-final-test-evaluation-v1",
        "training_selection_sha256": sha(selection_path),
        "checkpoint": locked["chosen"]["checkpoint"],
        "checkpoint_sha256": locked["checkpoint_sha256"],
        "checkpoint_lock": str(args.lock),
        "checkpoint_lock_sha256": sha(args.lock),
        "test_reference": str(reference_path),
        "test_reference_sha256": sha(reference_path),
        "reserved_source_records": reference["records"],
        "records": records,
        "unavailable_source_records": unavailable,
        "reserved_count": len(reference["records"]),
        "available_count": len(records),
        "policy": "all delivered sources in frozen reserve; no model-outcome filtering; asset availability reported explicitly",
    }
    write_frozen(args.manifest, document)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "records": len(records),
                "unavailable": len(unavailable),
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    root = EXPERIMENT / "evaluation/final-test"
    lock = sub.add_parser("lock-checkpoint")
    lock.add_argument("--lock", type=Path, default=root / "checkpoint-lock.json")
    bind = sub.add_parser("bind-test")
    bind.add_argument("--lock", type=Path, default=root / "checkpoint-lock.json")
    bind.add_argument(
        "--manifest", type=Path, default=root / "evaluation-manifest.json"
    )
    bind.add_argument(
        "--allow-unavailable",
        action="store_true",
        help="report asset-missing sources separately against the full frozen reserve",
    )
    args = p.parse_args()
    (lock_checkpoint if args.command == "lock-checkpoint" else bind_test)(args)


if __name__ == "__main__":
    main()
