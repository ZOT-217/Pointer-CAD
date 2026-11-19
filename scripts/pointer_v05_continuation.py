"""Explicit, bounded Pilot128 continuation state; no model/data construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


TRAINER = "scripts/train_pointer_v05_scaleup.py"
CONTRACT = {
    "schema": "pointer-v05-b4-pilot128-continuation-v1",
    "parent_epochs": 2,
    "parent_lr": 1e-4,
    "start_step": 622,
    "additional_steps": 311,
    "final_step": 933,
    "epochs": 3,
    "actions_per_epoch": 2487,
    "accumulation": 8,
    "scheduler": "constant",
    "lr": 2.5e-5,
    "checkpoint_every": 25,
    "eval_every": 100,
    "evaluation_steps": [622, 722, 822, 933],
    "bn_batch_stats": True,
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text())
    for key, expected in CONTRACT.items():
        if config.get(key) != expected:
            raise ValueError(f"continuation contract differs: {key}")
    for key in (
        "parent_metadata_sha256",
        "parent_trainer_sha256",
        "parent_order_sha256",
        "validation_actions_sha256",
    ):
        value = config.get(key, "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid continuation identity: {key}")
    parent, output = Path(config["parent_checkpoint"]), Path(config["output"])
    if (
        not parent.is_absolute()
        or not output.is_absolute()
        or output.resolve() == parent.parent.resolve()
    ):
        raise ValueError("continuation must use a distinct absolute output directory")
    return config


def validate_arguments(args, config):
    if args.stage != "pilot128" or args.mode != "train" or args.checkpoint is not None:
        raise ValueError("continuation supports only Pilot128 training")
    for argument, key in (
        ("epochs", "epochs"),
        ("max_steps", "final_step"),
        ("accumulation", "accumulation"),
        ("lr", "lr"),
        ("checkpoint_every", "checkpoint_every"),
        ("eval_every", "eval_every"),
    ):
        if getattr(args, argument) != config[key]:
            raise ValueError(f"continuation argument differs: {argument}")
    if args.output.resolve() != Path(config["output"]).resolve():
        raise ValueError("continuation output differs from its explicit configuration")
    parent = Path(config["parent_checkpoint"]).resolve()
    if (
        args.resume
        and args.resume.resolve() != parent
        and args.resume.resolve().parent != args.output.resolve()
    ):
        raise ValueError(
            "resume must be the pinned parent or a continuation checkpoint"
        )
    if args.resume is None or args.resume.resolve() == parent:
        if any(
            path.is_file() and path.stat().st_size
            for path in args.output.glob("step-*.pt")
        ):
            raise ValueError(
                "continuation checkpoints already exist; use the automatic-resume launcher"
            )


def validate_parent(saved, runtime_metadata, config, order_digest):
    """Allow only the declared budget/LR and trainer-source transition from the pinned parent."""
    if digest(saved["metadata"]) != config["parent_metadata_sha256"]:
        raise ValueError("parent checkpoint metadata identity mismatch")
    expected = {
        **runtime_metadata,
        "lr": config["parent_lr"],
        "epochs": config["parent_epochs"],
        "max_steps": config["start_step"],
        "source_sha256": {
            **runtime_metadata["source_sha256"],
            TRAINER: config["parent_trainer_sha256"],
        },
    }
    if saved["metadata"] != expected:
        raise ValueError("parent/model/data/source compatibility mismatch")
    if (saved["global_step"], saved["epoch"], saved["cursor"]) != (
        config["start_step"],
        config["parent_epochs"] - 1,
        config["actions_per_epoch"],
    ):
        raise ValueError("parent is not the completed step-622 epoch boundary")
    if (
        saved["order_hash"] != config["parent_order_sha256"]
        or saved["consumed_hash"] != config["parent_order_sha256"]
        or order_digest != config["parent_order_sha256"]
    ):
        raise ValueError("parent action order differs")


def continuation_metadata(
    runtime_metadata, config, train_actions_sha256, source_sha256
):
    if (
        runtime_metadata["validation_actions_sha256"]
        != config["validation_actions_sha256"]
    ):
        raise ValueError("fixed validation action subset differs from the parent")
    return {
        **runtime_metadata,
        "source_sha256": {**runtime_metadata["source_sha256"], **source_sha256},
        "continuation": {
            "configuration": config,
            "scheduler": "ConstantLR(factor=1)",
            "fixed_train_actions_sha256": train_actions_sha256,
            "primary_fixed_eval": "eval_uvnet_bn_batch_stats",
            "parent_trainer_source_transition": {
                "from": config["parent_trainer_sha256"],
                "to": runtime_metadata["source_sha256"][TRAINER],
            },
        },
    }


def constant_scheduler(optimizer, config, *, from_parent=False):
    if from_parent:
        # Moments and per-parameter Adam counters remain untouched. initial_lr is
        # scheduler bookkeeping, explicitly changed with the new LR policy.
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = config["lr"]
    return torch.optim.lr_scheduler.ConstantLR(
        optimizer, factor=1.0, total_iters=config["additional_steps"]
    )


def validate_position(epoch, cursor, step, order, config):
    if epoch != config["parent_epochs"] or len(order) != config["actions_per_epoch"]:
        raise ValueError("continuation epoch/action population differs")
    block = config["accumulation"]
    if not 0 <= cursor <= len(order) or (cursor != len(order) and cursor % block):
        raise ValueError("invalid continuation optimizer boundary")
    expected_step = config["start_step"] + (cursor + block - 1) // block
    if (
        step != expected_step
        or not config["start_step"] <= step <= config["final_step"]
    ):
        raise ValueError(
            "continuation global step differs from consumed actions/budget"
        )


def validate_lr(optimizer, scheduler, step, config):
    state = scheduler.state_dict()
    if (
        not isinstance(scheduler, torch.optim.lr_scheduler.ConstantLR)
        or state["factor"] != 1.0
        or state["total_iters"] != config["additional_steps"]
        or state["last_epoch"] != step - config["start_step"]
        or any(
            group["lr"] != config["lr"] or group["initial_lr"] != config["lr"]
            for group in optimizer.param_groups
        )
        or any(lr != config["lr"] for lr in state["base_lrs"] + state["_last_lr"])
    ):
        raise ValueError("continuation constant positive LR/scheduler state differs")


def evaluation_path(output, step):
    return Path(output) / f"fixed-eval-step-{step:08d}.json"


def read_evaluation(output, step, metadata):
    path = evaluation_path(output, step)
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if (
        report.get("metadata_sha256") != digest(metadata)
        or report.get("global_step") != step
        or any(
            report[split]["model_mode"] != "eval_uvnet_bn_batch_stats"
            for split in ("train", "validation")
        )
    ):
        raise ValueError("existing fixed E1 evaluation identity differs")
    return report


def publish_evaluation(output, step, metadata, train, validation):
    report = {
        "phase": "fixed_eval",
        "global_step": step,
        "stage": metadata.get("stage", "pilot128"),
        "checkpoint": str(Path(output) / f"step-{step:08d}.pt"),
        "metadata_sha256": digest(metadata),
        "train": train,
        "validation": validation,
    }
    path = evaluation_path(output, step)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, sort_keys=True) + "\n")
    tmp.replace(path)
    return report
