#!/usr/bin/env python3
"""Owner-context B4 training with one synchronized action objective per update."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
from pathlib import Path
import random
import re
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoProcessor

from models.crs_pointercad import CRSExpandedPointerCAD, Stage2QwenCollator
from models.crs_pointercad.action_order import order_digest
from scripts import pointer_v05_train2k_data as train2k_data
from scripts import pointer_v05_continuation as reports
from scripts import train_pointer_v05_scaleup as owner
from scripts import train_provisional_v2_vlm as legacy
from scripts.pointer_v05_ddp import (
    ActionLossModule,
    RankConfig,
    action_blocks,
    configure_cuda,
    global_loss_factor,
    publish_checkpoint,
    rank_zero_call,
    restore_checkpoint,
)
from scripts.pointer_v05_scaleup_common import (
    INDEX,
    MODEL,
    ROOT,
    ShardedCorpus,
    load,
    sha,
    stage_records,
)
from scripts.train_pointer_v05_vlm import gradient_report, trainable_digest


FORMAT = "pointer-v05-b4-owner-ddp-ce-v1"


def repair_metrics_tail(path):
    if not path.exists():
        return
    content = path.read_bytes()
    if not content or content.endswith(b"\n"):
        return
    tail_start = content.rfind(b"\n") + 1
    try:
        json.loads(content[tail_start:])
    except (UnicodeDecodeError, json.JSONDecodeError):
        with path.open("rb+") as stream:
            stream.truncate(tail_start)
    else:
        with path.open("ab") as stream:
            stream.write(b"\n")


def emit(path, payload):
    line = json.dumps(payload, sort_keys=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def latest_checkpoint(output):
    files = []
    for path in output.glob("step-*.pt"):
        if (
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size
            and re.fullmatch(r"step-[0-9]{8}\.pt", path.name)
        ):
            files.append(path)
    if not files and (output / "metrics.jsonl").exists():
        raise ValueError(
            "metrics exist without a complete checkpoint; preserve this run for inspection"
        )
    return str(max(files, key=lambda item: item.name)) if files else None


def from_rank_zero(rank, callback):
    value = rank_zero_call(rank, callback)
    if rank.world_size > 1:
        message = [value]
        dist.broadcast_object_list(message, src=0)
        value = message[0]
    return value


def global_sum(values, rank, device):
    result = torch.tensor(values, dtype=torch.float64, device=device)
    if rank.world_size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result.tolist()


def max_rank_seconds(seconds, rank, device):
    result = torch.tensor(seconds, dtype=torch.float64, device=device)
    if rank.world_size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return float(result)


def peak_memory(rank, device):
    local = {
        "rank": rank.rank,
        "local_rank": rank.local_rank,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
    gathered = [None] * rank.world_size
    if rank.world_size > 1:
        dist.all_gather_object(gathered, local)
    else:
        gathered[0] = local
    return gathered


def throughput_summary(path, final_step):
    steps, checkpoints, evaluations = {}, {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        step = row.get("global_step")
        if row.get("phase") == "optimizer":
            steps[step] = row
        elif row.get("phase") == "checkpoint":
            checkpoints[step] = row
        elif row.get("phase") == "fixed_eval_timing":
            if not row["reused_report"] or step not in evaluations:
                evaluations[step] = row
    if set(steps) != set(range(1, final_step + 1)):
        raise ValueError("metrics do not contain every completed optimizer update")
    training_seconds = sum(row["training_step_seconds"] for row in steps.values())
    actions = sum(row["global_actions"] for row in steps.values())
    return {
        "optimizer_updates": final_step,
        "global_actions": actions,
        "owner_gradient_updates": sum(
            row.get("owner_gradient_ranks", 0) > 0 for row in steps.values()
        ),
        "training_only_seconds": training_seconds,
        "training_only_optimizer_steps_per_second": final_step / training_seconds,
        "training_only_global_actions_per_second": actions / training_seconds,
        "checkpoint_save_seconds": sum(row["seconds"] for row in checkpoints.values()),
        "fixed_e1_seconds": sum(row["seconds"] for row in evaluations.values()),
    }


def run(args, rank, invocation_started):
    device = configure_cuda(rank)
    if rank.world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://", timeout=timedelta(minutes=60)
        )
    corpus = evaluation_corpus = None
    try:
        if (
            args.global_actions_per_update < rank.world_size
            or args.global_actions_per_update % rank.world_size
        ):
            raise ValueError(
                "global actions/update must be a positive multiple of WORLD_SIZE"
            )
        if args.epochs < 1 or args.checkpoint_every < 1 or args.eval_every < 1:
            raise ValueError("invalid epoch, checkpoint or E1 interval")
        if args.max_steps is not None and args.max_steps < 1:
            raise ValueError("max-steps must be positive")
        args.output.mkdir(parents=True, exist_ok=True)
        path = from_rank_zero(rank, lambda: latest_checkpoint(args.output))
        index = from_rank_zero(rank, owner.validate_index)
        validation_ids = {
            tuple(row["identity"])
            for row in index["records"]
            if row["phase"] == "heldout"
        }
        selection = None
        if args.stage == "train2k":
            if args.train2k_selection is None:
                raise ValueError("Train2K requires the existing frozen selection")
            selection = from_rank_zero(
                rank,
                lambda: train2k_data.validate_selection(
                    load(args.train2k_selection), validation_ids=validation_ids
                ),
            )
            train_ids = {tuple(row["identity"]) for row in selection["records"]}
            fixed_train_ids = set(map(tuple, selection["fit_record_identities"]))
        else:
            train_ids = stage_records(index, args.stage)
            fixed_train_ids = (
                train_ids
                if args.stage == "pilot128"
                else stage_records(index, "pilot128")
            )
        if train_ids & validation_ids:
            raise ValueError("training selection overlaps fixed E1")
        random.seed(owner.SEED)
        np.random.seed(owner.SEED)
        torch.manual_seed(owner.SEED)
        if selection is None:
            corpus = ShardedCorpus(
                index, train_ids | validation_ids, args.output, read_only=True
            )
            evaluation_corpus = corpus
        else:
            corpus = train2k_data.Train2KCorpus(selection)
            evaluation_corpus = ShardedCorpus(
                index, validation_ids, args.output, read_only=True
            )
        first = corpus.records[next(iter(sorted(train_ids)))].supervision
        grammar = {token: i for i, token in enumerate(first["grammar_vocabulary"])}
        processor = AutoProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False
        )
        collator = Stage2QwenCollator(
            processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
        )
        order_for = lambda epoch: owner.action_order(corpus, train_ids, epoch)
        validation_examples = owner.fixed_examples(evaluation_corpus, validation_ids)
        train_examples = owner.fixed_examples(corpus, fixed_train_ids)
        actions_per_epoch = len(order_for(0))
        updates_per_epoch = math.ceil(
            actions_per_epoch / args.global_actions_per_update
        )
        full_updates = args.epochs * updates_per_epoch
        max_steps = full_updates if args.max_steps is None else args.max_steps
        if max_steps > full_updates:
            raise ValueError("max-steps exceeds the global action schedule")
        model = CRSExpandedPointerCAD(
            qwen_model=str(MODEL),
            dtype="bf16",
            use_lora=True,
            lora_rank=8,
            hidden_dim=2048,
            pointer_dim=128,
            grammar_vocab_size=len(grammar),
            registry_context_mode="TYPE_POOLED",
            use_native_brep=True,
            numeric_profile="v05",
            native_activation_checkpoint=True,
            native_efficient_attention=True,
            native_bf16_autocast=True,
            edge_owner_context=True,
        ).to(device)
        model.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if any(
            parameter.requires_grad
            for parameter in model.base_model.visual.parameters()
        ):
            raise ValueError(
                "Qwen visual features must remain frozen outside DDP.forward"
            )
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_steps
        )
        wrapper = ActionLossModule(model)
        train_module = (
            DistributedDataParallel(
                wrapper,
                device_ids=[rank.local_rank],
                output_device=rank.local_rank,
                find_unused_parameters=True,
                broadcast_buffers=False,
            )
            if rank.world_size > 1
            else wrapper
        )
        shards = from_rank_zero(
            rank, lambda: {name: sha(MODEL / name) for name in legacy.BASE_SHARDS}
        )
        if shards != legacy.BASE_SHARDS:
            raise ValueError("Qwen backbone differs from accepted baseline")
        source_paths = (
            "scripts/train_pointer_v05_ddp.py",
            "scripts/pointer_v05_ddp.py",
            "scripts/train_pointer_v05_scaleup.py",
            "scripts/pointer_v05_scaleup_common.py",
            "scripts/train_provisional_v2_vlm.py",
            "scripts/train_pointer_v05_vlm.py",
            "scripts/pointer_v05_continuation.py",
            *(
                str(file.relative_to(ROOT))
                for file in sorted((ROOT / "models/crs_pointercad").glob("*.py"))
            ),
        )
        if selection is not None:
            source_paths += ("scripts/pointer_v05_train2k_data.py",)
        sources = from_rank_zero(
            rank, lambda: {name: sha(ROOT / name) for name in source_paths}
        )
        metadata = {
            "checkpoint_format": FORMAT,
            "representation": "pointer/0.2",
            "supervision": "0.5-causal-targets",
            "pointer_objective": "single_positive_ce",
            "index_sha256": from_rank_zero(
                rank, lambda: sha(args.train2k_selection if selection else INDEX)
            ),
            "stage": args.stage,
            "seed": owner.SEED,
            "lr": args.lr,
            "epochs": args.epochs,
            "max_steps": max_steps,
            "accumulation": args.global_actions_per_update // rank.world_size,
            "global_actions_per_update": args.global_actions_per_update,
            "world_size": rank.world_size,
            "local_world_size": rank.local_world_size,
            "validation_actions_sha256": order_digest(validation_examples),
            "trainable_shapes": {
                name: list(p.shape)
                for name, p in model.named_parameters()
                if p.requires_grad
            },
            "trainable_dtypes": {
                name: str(p.dtype)
                for name, p in model.named_parameters()
                if p.requires_grad
            },
            "grammar_classes": list(grammar),
            "base_revision": legacy.BASE_REVISION,
            "base_shards": shards,
            "source_sha256": sources,
            "owner_state_context": {
                "feature": "pre-action owner BODY embedding",
                "added_parameters": sum(
                    p.numel() for p in model.edge_owner_context.parameters()
                ),
            },
            "training_image_protocol": (
                selection["training_image_protocol"]
                if selection
                else "legacy Arrow image_0..image_7"
            ),
            "fixed_validation_image_protocol": "legacy Arrow image_0..image_7",
        }
        if metadata["owner_state_context"]["added_parameters"] != 16384:
            raise ValueError("Owner projection parameter count differs")
        epoch = cursor = step = 0
        if path:
            saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            saved_epoch = int(saved["epoch"])
            resume_order = order_for(min(saved_epoch, args.epochs - 1))
            epoch, cursor, step = restore_checkpoint(
                saved, model, optimizer, scheduler, metadata, resume_order, rank
            )
            del saved
            if step != epoch * updates_per_epoch + math.ceil(
                cursor / args.global_actions_per_update
            ):
                raise ValueError("checkpoint step and global action cursor disagree")
            if scheduler.last_epoch != step:
                raise ValueError(
                    "checkpoint scheduler does not match global optimizer step"
                )
        else:
            random.seed(owner.SEED + rank.rank)
            np.random.seed(owner.SEED + rank.rank)
            torch.manual_seed(owner.SEED + rank.rank)
        log = args.output / "metrics.jsonl"
        if rank.rank == 0:
            repair_metrics_tail(log)
            emit(
                log,
                {
                    "phase": "startup",
                    "stage": args.stage,
                    "global_step": step,
                    "resume": path,
                    "world_size": rank.world_size,
                    "local_world_size": rank.local_world_size,
                    "global_actions_per_update": args.global_actions_per_update,
                    "actions_per_rank_per_update": metadata["accumulation"],
                    "train_records": len(train_ids),
                    "validation_records": len(validation_ids),
                    "actions_per_epoch": actions_per_epoch,
                    "updates_per_epoch": updates_per_epoch,
                    "max_steps": max_steps,
                    "initial_trainable_sha256": trainable_digest(model)
                    if not path
                    else None,
                    "fixed_train_actions": len(train_examples),
                    "fixed_validation_actions": len(validation_examples),
                },
            )

        def checkpoint(current_epoch, current_cursor, current_step, order):
            started = time.perf_counter()
            publish_checkpoint(
                args.output / f"step-{current_step:08d}.pt",
                model,
                optimizer,
                scheduler,
                metadata,
                current_epoch,
                current_cursor,
                current_step,
                order,
                rank,
            )
            seconds = max_rank_seconds(time.perf_counter() - started, rank, device)
            if rank.rank == 0:
                emit(
                    log,
                    {
                        "phase": "checkpoint",
                        "global_step": current_step,
                        "seconds": seconds,
                        "peak_vram_by_rank": peak_memory(rank, device),
                    },
                )
            else:
                peak_memory(rank, device)

        def fixed_evaluation(current_step):
            def evaluate_on_zero():
                started = time.perf_counter()
                report = reports.read_evaluation(args.output, current_step, metadata)
                reused = report is not None
                if report is None:
                    train = owner.evaluate(
                        model, corpus, collator, train_examples, bn_batch_stats=True
                    )
                    validation = owner.evaluate(
                        model,
                        evaluation_corpus,
                        collator,
                        validation_examples,
                        bn_batch_stats=True,
                    )
                    report = reports.publish_evaluation(
                        args.output, current_step, metadata, train, validation
                    )
                emit(log, report)
                emit(
                    log,
                    {
                        "phase": "fixed_eval_timing",
                        "global_step": current_step,
                        "seconds": time.perf_counter() - started,
                        "reused_report": reused,
                    },
                )

            rank_zero_call(rank, evaluate_on_zero)

        if not path:
            checkpoint(0, 0, 0, order_for(0))
        if step == 0:
            fixed_evaluation(0)
        if step == max_steps:
            if not from_rank_zero(
                rank,
                lambda: reports.read_evaluation(args.output, step, metadata)
                is not None,
            ):
                fixed_evaluation(step)
            if rank.rank == 0:
                already_complete = any(
                    json.loads(line).get("phase") == "complete"
                    and json.loads(line).get("global_step") == step
                    for line in log.read_text(encoding="utf-8").splitlines()
                )
                payload = {
                    "phase": "already_complete" if already_complete else "complete",
                    "global_step": step,
                    "throughput": throughput_summary(log, step),
                    "end_to_end_invocation_seconds": time.perf_counter()
                    - invocation_started,
                    "peak_vram_by_rank": peak_memory(rank, device),
                }
                emit(log, payload)
            else:
                peak_memory(rank, device)
            return
        if (
            path
            and step > 0
            and (step % args.eval_every == 0 or cursor == actions_per_epoch)
        ):
            fixed_evaluation(step)
        signal.signal(signal.SIGTERM, legacy.request_stop)
        signal.signal(signal.SIGINT, legacy.request_stop)
        cached_key = sequence = visual = None
        for current_epoch in range(epoch, args.epochs):
            order = order_for(current_epoch)
            for block, per_rank, next_cursor in action_blocks(
                order, args.global_actions_per_update, rank.world_size, cursor
            ):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                local_actions = per_rank[rank.rank]
                microsteps = max(len(items) for items in per_rank)
                local_loss_sum = 0.0
                torch.cuda.synchronize(device)
                train_started = time.perf_counter()
                for microstep in range(microsteps):
                    action_item = (
                        local_actions[microstep]
                        if microstep < len(local_actions)
                        else None
                    )
                    if action_item is not None:
                        key, action = action_item
                        if key != cached_key:
                            sequence = corpus.collate_record(key, collator)
                            visual = model.encode_visual(
                                sequence.pixel_values, sequence.image_grid_thw
                            )
                            cached_key = key
                        state, brep = corpus.state_for(key, action)
                    else:
                        action = state = brep = None
                    context = (
                        train_module.no_sync()
                        if rank.world_size > 1 and microstep + 1 < microsteps
                        else nullcontext()
                    )
                    with context:
                        loss = train_module(
                            sequence,
                            corpus.records[key].supervision if action_item else None,
                            action,
                            state,
                            brep,
                            visual,
                        )
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("nonfinite action loss")
                        (
                            loss * global_loss_factor(rank.world_size, len(block))
                        ).backward()
                    if action_item is not None:
                        local_loss_sum += float(loss.detach())
                    del loss, state, brep
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                torch.cuda.synchronize(device)
                train_seconds = max_rank_seconds(
                    time.perf_counter() - train_started, rank, device
                )
                step += 1
                cursor = next_cursor
                gradients = (
                    gradient_report(model)
                    if rank.rank == 0 and step % args.checkpoint_every == 0
                    else None
                )
                owner_gradient = model.edge_owner_context.projection.weight.grad
                owner_active = int(
                    owner_gradient is not None
                    and bool(torch.count_nonzero(owner_gradient))
                )
                loss_sum, global_count, owner_gradient_ranks = global_sum(
                    (local_loss_sum, len(local_actions), owner_active), rank, device
                )
                if int(global_count) != len(block):
                    raise ValueError(
                        "rank action accounting differs from the global optimizer block"
                    )
                stop_local = (
                    legacy._STOP
                    or step >= max_steps
                    or (
                        args.max_wall_seconds
                        and time.perf_counter() - invocation_started
                        >= args.max_wall_seconds - 900
                    )
                )
                stop_flag = global_sum((int(bool(stop_local)),), rank, device)[0] > 0
                evaluation_due = (
                    step % args.eval_every == 0
                    or cursor == len(order)
                    or step == max_steps
                )
                save_due = (
                    step % args.checkpoint_every == 0 or evaluation_due or stop_flag
                )
                if rank.rank == 0:
                    emit(
                        log,
                        {
                            "phase": "optimizer",
                            "global_step": step,
                            "epoch": current_epoch + 1,
                            "cursor": cursor,
                            "global_actions": len(block),
                            "mean_action_loss": loss_sum / len(block),
                            "owner_gradient_ranks": int(owner_gradient_ranks),
                            "training_step_seconds": train_seconds,
                            "learning_rates": [
                                group["lr"] for group in optimizer.param_groups
                            ],
                            "gradients": gradients,
                        },
                    )
                if save_due:
                    checkpoint(current_epoch, cursor, step, order)
                if evaluation_due:
                    fixed_evaluation(step)
                    cached_key = sequence = visual = None
                if stop_flag:
                    if step == max_steps:
                        if rank.rank == 0:
                            emit(
                                log,
                                {
                                    "phase": "complete",
                                    "global_step": step,
                                    "throughput": throughput_summary(log, step),
                                    "end_to_end_invocation_seconds": time.perf_counter()
                                    - invocation_started,
                                    "peak_vram_by_rank": peak_memory(rank, device),
                                },
                            )
                        else:
                            peak_memory(rank, device)
                    elif rank.rank == 0:
                        emit(
                            log,
                            {
                                "phase": "interrupted",
                                "global_step": step,
                                "end_to_end_invocation_seconds": time.perf_counter()
                                - invocation_started,
                            },
                        )
                    return
            cursor = 0
    finally:
        if corpus is not None:
            corpus.close()
        if evaluation_corpus is not None and evaluation_corpus is not corpus:
            evaluation_corpus.close()
        if rank.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("pilot128", "train512", "train2k"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train2k-selection", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--global-actions-per-update", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-wall-seconds", type=float, default=21600)
    args = parser.parse_args()
    run(args, RankConfig.from_env(), time.perf_counter())


if __name__ == "__main__":
    main()
