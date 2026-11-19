#!/usr/bin/env python3
"""Freeze launch configuration and bounded NCCL workload from prepared metadata."""

from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path
import shutil
from scripts.prepare_pointer_v06_train500k_actions import (
    EXPERIMENT,
    ROOT,
    TRAIN8K,
    rank,
    load,
    sha,
    write_frozen,
)


def main():
    data = EXPERIMENT / "data"
    selection = load(data / "selection.json")
    summary = load(data / "selection-summary.json")
    train_keys = {r["sample_key"] for r in selection["records"]}
    candidates = []
    for line in (data / "selected-metadata.jsonl").open():
        m = json.loads(line)
        if m["sample_key"] in train_keys:
            candidates.append(m)
    candidates.sort(
        key=lambda r: (
            rank(r["sample_key"], "train500k-nccl-smoke-v1"),
            r["sample_key"],
        )
    )
    action_pools = [[], [], [], []]
    for m in candidates:
        for action in m["action_metadata"]:
            if action["atoms"] > 256 or action["native_entities"] > 256:
                continue
            kinds = action["pointer_kinds"]
            category = (
                0
                if "EDGE" in kinds
                else 1
                if "PROFILE" in kinds
                else 2
                if "FACE" in kinds
                else 3
                if not kinds
                else None
            )
            if category is not None:
                action_pools[category].append(
                    {
                        "identity": m["record"]["identity"],
                        "action": action["action"],
                        "operation": action["operation"],
                        "pointer_kinds": kinds,
                        "native_entities": action["native_entities"],
                        "action_atoms": action["atoms"],
                    }
                )
    assert all(len(pool) >= 5 for pool in action_pools)
    workload = [action_pools[r][a] for a in range(4) for r in range(4)]
    # action_blocks rotates the second block's first slot to rank 1: counts 0,1,1,1.
    workload.extend(action_pools[r][4] for r in range(1, 4))
    assert len({(tuple(a["identity"]), a["action"]) for a in workload}) == 19
    write_frozen(data / "nccl-smoke-workload.json", workload)
    wanted = {tuple(a["identity"]) for a in workload}
    rows = [r for r in selection["records"] if tuple(r["identity"]) in wanted]
    smoke = {
        **selection,
        "records": rows,
        "distinct_train_records": len(rows),
        "development_records": [],
        "fit_record_identities": [r["identity"] for r in rows],
        "selection_purpose": "smoke",
        "actions_per_epoch": sum(r["actions"] for r in rows),
        "pointer_targets_per_epoch": sum(r["pointers"] for r in rows),
    }
    write_frozen(data / "nccl-smoke-selection.json", smoke)
    evaluation = EXPERIMENT / "evaluation"
    evaluation.mkdir(exist_ok=True)
    old = TRAIN8K.parents[1] / "evaluation/termination-probe-manifest.json"
    for source, name in [
        (old, "termination-probe-manifest.json"),
        (
            ROOT / "benchmarks/pointer_v06_freegen_20261023/manifest.json",
            "freegen-manifest.json",
        ),
    ]:
        target = evaluation / name
        if target.exists():
            assert target.read_bytes() == source.read_bytes()
        else:
            shutil.copyfile(source, target)
    total = selection["actions_per_epoch"]
    per_epoch = math.ceil(total / 16)
    run = EXPERIMENT / "training/train500k-actions-ddp4-batch16-owner-state-context"
    for path in [
        run,
        EXPERIMENT / "smoke",
        EXPERIMENT / "validation",
        evaluation / "internal-dev",
        evaluation / "final-test",
    ]:
        path.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "B+ v0.6 Train500K-Actions",
        "base_commit": "db004c7c02ddbba2238197b84692c3e13651fd1a",
        "selection": str(data / "selection.json"),
        "selection_sha256": sha(data / "selection.json"),
        "selection_summary": str(data / "selection-summary.json"),
        "split_policy": str(data / "split-policy.json"),
        "output": str(run),
        "base_model": "/mnt/afs/L202500475/outputs/model/base/Qwen2.5-VL-3B-Instruct",
        "base_revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "initialization": "fresh original base; fresh LoRA/Native/Grammar/Pointer/numeric/Owner heads, no Train8K weights",
        "training_records": len(selection["records"]),
        "actions_per_epoch": total,
        "pointer_targets_per_epoch": selection["pointer_targets_per_epoch"],
        "grammar_targets_per_epoch": summary["training"]["grammar_targets"],
        "nested_train8k_records": 8192,
        "internal_dev_records": 512,
        "fixed_e1_records": 128,
        "epochs": 2,
        "world_size": 4,
        "global_actions_per_update": 16,
        "actions_per_rank_per_update": 4,
        "batch_actions": 2,
        "qwen_microbatches_per_rank_per_full_update": 2,
        "batch_max_padded_tokens": 2304,
        "batch_max_native_entities": 1024,
        "sequential_fallback": True,
        "precision": "bf16",
        "lora_rank": 8,
        "qwen_and_native_activation_checkpointing": "unchanged; non-reentrant",
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "scheduler": "CosineAnnealingLR",
        "scheduler_T_max": 2 * per_epoch,
        "training_seed": 20261016,
        "updates_per_epoch": per_epoch,
        "expected_optimizer_updates": 2 * per_epoch,
        "final_block_actions_per_epoch": total % 16 or 16,
        "loss_normalization": "global Action mean, including partial blocks",
        "checkpoint_every": 750,
        "eval_every": 10000,
        "training_metrics": "loss",
        "internal_dev_monitoring": "same-allocation rank-zero evaluation: fixed first 128 Dev records at E1 boundaries; full 512 at each epoch end",
        "internal_dev_evaluation": True,
        "checkpoint_selection": "minimum full Internal Dev mean Action loss among two epoch ends; tie goes to earlier; E1 comparison only",
        "final_test": str(summary["official_test_final_reserve_records"])
        + " official Test source UUIDs outside all legacy indexed sources and all other official splits; bind after checkpoint lock",
        "nccl_smoke": {
            "launcher": "config/pointer_v06_train500k_nccl_smoke.sh",
            "workload_actions": 19,
            "block_counts": [16, 3],
            "warmup_passes": 1,
            "normal_measured_passes": 1,
            "forced_fallback_passes": 1,
            "total_optimizer_updates": 6,
            "max_wall_seconds": 1800,
            "gpu_work_executed": False,
        },
        "comparability_note": "global batch16 differs from Train8K batch8; data volume and optimizer batching both change",
        "runtime_assumptions": {
            "historical_source": "Train2K measured 4.246746 s/update, not a completed Train8K timing",
            "historical_mean_step_seconds": 46569.83 / 10966,
            "training_hours_at_historical_mean": 2
            * per_epoch
            * (46569.83 / 10966)
            / 3600,
            "planning_hours": [65, 100],
            "measured_batch2_or_four_rank_speedup": None,
            "post_smoke_formula": "production hours ~= 62502 * representative seconds/update / 3600 + startup/eval/I/O; tiny smoke is not tail representative",
        },
        "memory_assumptions": {
            "gpu": "four H100 80GB; smoke fails if peak reserved >=95% of device memory",
            "historical_peak_allocated_bytes_per_rank": 61367425536,
            "host": "existing eager corpus loads all selected JSON on each rank; provision about 1 TiB host RAM pending actual startup RSS",
            "selected_overlay_bytes": summary["training"]["overlay_bytes_total"],
            "checkpoint_storage_gb_budget": 30,
        },
        "artifact_hashes": {
            str(p.relative_to(EXPERIMENT)): sha(p) for p in sorted(data.glob("*.json"))
        },
        "evaluation_manifest_hashes": {
            p.name: sha(p) for p in sorted(evaluation.glob("*manifest.json"))
        },
    }
    write_frozen(ROOT / "config/pointer_v06_train500k_actions.json", config)
    write_frozen(EXPERIMENT / "experiment.json", config)
    print(
        json.dumps(
            {
                "records": len(selection["records"]),
                "actions": total,
                "updates": 2 * per_epoch,
                "smoke_records": len(rows),
                "smoke_actions": 19,
                "config": str(ROOT / "config/pointer_v06_train500k_actions.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
