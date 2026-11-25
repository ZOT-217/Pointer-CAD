#!/usr/bin/env python3
"""Canonical B3 v0.6 Owner Context training with accepted synchronized DDP."""

from __future__ import annotations

import argparse
from datetime import timedelta
from functools import partial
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
from models.crs_pointercad.native_v05 import V06_GRAMMAR_SHA256
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    training_action_losses_v06,
)
from scripts import pointer_v05_continuation as reports
from scripts import train_pointer_v05_scaleup as owner
from scripts import train_provisional_v2_vlm as legacy
from scripts.pointer_v05_ddp import (
    ActionLossModule,
    RankConfig,
    action_blocks,
    configure_cuda,
    publish_checkpoint,
    rank_zero_call,
    restore_checkpoint,
)
from scripts.pointer_v05_scaleup_common import MODEL, ROOT, sha
from pcad_extended.training.timing import (
    timing_for,
    span,
    start_diagnostics,
    gc_freeze_configuration,
    apply_gc_freeze,
)
from pcad_extended.training.batching import (
    ActionBatchPolicy,
    action_optimizer_update,
    SINGLETON_EXCEPTION,
    load_excluded_actions,
    excluded_action_entry,
    oversized_action_entry,
    ExclusionStatistics,
)
from scripts.train_pointer_v05_vlm import gradient_report, trainable_digest


FORMAT = "pointer-v06-b4-owner-ddp-ce-v1"


def build_v06_model(grammar, device):
    if len(grammar) != 121:
        raise ValueError("pointer/0.3 needs exactly 121 grammar labels")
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
        parameter.requires_grad for parameter in model.base_model.visual.parameters()
    ):
        raise ValueError("Qwen visual features must remain frozen outside DDP.forward")
    return model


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
    freeze_config = gc_freeze_configuration()
    start_diagnostics(rank.rank)
    print(
        json.dumps(
            dict(
                event="gc_freeze_configuration",
                rank=rank.rank,
                configuration=freeze_config,
            )
        ),
        flush=True,
    )
    device = configure_cuda(rank)
    if rank.world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://", timeout=timedelta(minutes=60)
        )
    corpus = evaluation_corpus = None
    try:
        batch_policy = ActionBatchPolicy(
            args.batch_actions,
            args.batch_max_padded_tokens,
            args.batch_max_native_entities,
        )
        if args.batch_actions == 2 and args.training_metrics != "loss":
            raise ValueError(
                "Batch2 requires --training-metrics loss; fixed E1 remains unchanged"
            )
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
        selection = from_rank_zero(rank, lambda: load_v06_selection(args.selection))
        if (
            args.internal_dev_evaluation
            and len(selection.get("development_records", [])) != 512
        ):
            raise ValueError(
                "Internal Dev monitoring requires a frozen 512-record development set"
            )
        if args.require_full_selection and selection["selection_purpose"] not in {
            "full_train2k",
            "full_train8k",
            "full_train500k_actions",
        }:
            raise ValueError(
                "long v0.6 training requires a frozen full selection and 128 fixed E1 records"
            )
        train_ids = {tuple(row["identity"]) for row in selection["records"]}
        validation_ids = {
            tuple(row["identity"]) for row in selection["validation_records"]
        }
        fixed_train_ids = set(map(tuple, selection["fit_record_identities"]))
        if train_ids & validation_ids:
            raise ValueError("training selection overlaps fixed E1")
        random.seed(owner.SEED)
        np.random.seed(owner.SEED)
        torch.manual_seed(owner.SEED)
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        evaluation_corpus = CertifiedPointerV06Corpus(selection, split="validation")
        first = corpus.records[next(iter(sorted(train_ids)))].supervision
        sketch_version = first.get("sketch_version")
        if sketch_version != getattr(args, "sketch_version", None):
            raise ValueError("training flag and overlay Sketch versions differ")
        grammar = {token: i for i, token in enumerate(first["grammar_vocabulary"])}
        if (
            len(grammar) != 121
            or first["grammar_vocabulary_sha256"] != V06_GRAMMAR_SHA256
        ):
            raise ValueError(
                "training sample is not the canonical 121-label B3 grammar"
            )
        unified = getattr(args, "unified_initialization", None)
        if unified:
            from models.crs_pointercad.unified import factory
            from types import SimpleNamespace

            bundle = factory(SimpleNamespace(initialization=unified), device)
            model, processor = bundle["model"], bundle["processor"]
            if list(bundle["grammar"]) != list(grammar):
                raise ValueError("unified initialization grammar differs")
            if (
                args.initialize_from
                or args.pointer_mode != "P0"
                or args.pointer_random_order
                or args.gnn_candidate_context
            ):
                raise ValueError(
                    "unified config owns Pointer/Numeric options; use a config control"
                )
            if args.unified_config:
                from models.crs_pointercad.unified import attach_contract

                config = json.loads(args.unified_config.read_text())
                if (
                    config["sketch"] != model.unified_config["sketch"]
                    or config["backbone"] != model.unified_config["backbone"]
                ):
                    raise ValueError(
                        "control config must preserve shared initialization numeric/backbone contract"
                    )
                tensors = {
                    n: v.detach().clone()
                    for n, v in model.numeric_encoder.state_dict().items()
                }
                attach_contract(model, config, restoring=True)
                model.numeric_encoder.load_state_dict(tensors)
            if args.numeric_role_overrides:
                from scripts.validate_unified import apply_role_overrides

                apply_role_overrides(
                    model, json.loads(args.numeric_role_overrides.read_text())
                )
            if not sketch_version or model.sketch_version != sketch_version:
                raise ValueError(
                    "unified trainer requires published Sketch2.1 overlays"
                )
            # Validate actual required roles up front; never silently admit NURBS defaults.
            from models.crs_pointercad.unified import validate_config

            roles = {
                site["numeric_role"]
                for c in (corpus, evaluation_corpus)
                for r in c.records.values()
                for site in r.supervision["numeric_sidecar"]
            }
            validate_config(model.unified_config, roles)
            model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.native_activation_checkpoint = True
        else:
            processor = AutoProcessor.from_pretrained(
                MODEL, local_files_only=True, use_fast=False
            )
        collator = Stage2QwenCollator(
            processor,
            grammar_vocabulary=grammar,
            stage2_conditioning="multiview_vlm",
            sketch_version=sketch_version,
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
        if not unified:
            model = build_v06_model(grammar, device)
        if sketch_version and not unified:
            from models.crs_pointercad.numeric_v2 import (
                enable_numeric_v2,
                NumericFeedbackConfig,
            )

            enable_numeric_v2(
                model,
                NumericFeedbackConfig(length_scale=args.numeric_feedback_length_scale),
            )
        if getattr(args, "initialize_from", None):
            if not sketch_version or path:
                raise ValueError(
                    "--initialize-from is a v2 weight-only start, exclusive with resume"
                )
            initial = torch.load(
                args.initialize_from, map_location="cpu", weights_only=False, mmap=True
            )
            if initial.get("format") != FORMAT or initial["metadata"].get(
                "sketch_version"
            ):
                raise ValueError(
                    "v2 initialization requires the original B+ checkpoint"
                )
            expected = {
                n: t
                for n, t in model.state_dict().items()
                if not n.startswith("numeric_encoder.")
                and (
                    n in initial["metadata"]["trainable_shapes"]
                    or not n.startswith("base_model.")
                )
            }
            if set(expected) != set(initial["model"]) or any(
                initial["model"][n].shape != t.shape
                or initial["model"][n].dtype != t.dtype
                for n, t in expected.items()
            ):
                raise ValueError("B+ checkpoint tensor contract differs")
            incompatible = model.load_state_dict(initial["model"], strict=False)
            if incompatible.unexpected_keys:
                raise ValueError("unexpected initialization weights")
            missing_trainable = {
                n
                for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith("numeric_encoder.")
            } & set(incompatible.missing_keys)
            if missing_trainable:
                raise ValueError("initialization lacks trainable B+ weights")
            del initial
        if not unified:
            from models.crs_pointercad.selection import configure_pointer

            configure_pointer(
                model,
                getattr(args, "pointer_mode", "P0"),
                random_order=getattr(args, "pointer_random_order", False),
                objective=getattr(args, "pointer_set_objective", "bce"),
            )
            model.gnn_candidate_context = getattr(args, "gnn_candidate_context", False)
            model.gnn_context_scale = getattr(args, "gnn_context_scale", 0.1)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_steps
        )
        wrapper = ActionLossModule(
            model,
            loss_fn=partial(
                training_action_loss_v06,
                collect_metrics=args.training_metrics == "full",
            ),
            batch_loss_fn=training_action_losses_v06,
        )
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
        if unified:
            shards = bundle["metadata"]["model_revision"]
        else:
            shards = from_rank_zero(
                rank, lambda: {name: sha(MODEL / name) for name in legacy.BASE_SHARDS}
            )
            if shards != legacy.BASE_SHARDS:
                raise ValueError("Qwen backbone differs from accepted baseline")
        source_paths = (
            "scripts/pointer_v06_timing.py",
            "scripts/train_pointer_v06_ddp.py",
            "scripts/pointer_v05_ddp.py",
            "scripts/pointer_v06_batching.py",
            "models/brep_embed.py",
            "scripts/train_pointer_v05_scaleup.py",
            "scripts/pointer_v05_scaleup_common.py",
            "scripts/train_provisional_v2_vlm.py",
            "scripts/train_pointer_v05_vlm.py",
            "scripts/pointer_v05_continuation.py",
            "scripts/prepare_pointer_v06_train2k.py",
            "scripts/prepare_pointer_v06_train8k.py",
            *(
                str(file.relative_to(ROOT))
                for file in sorted((ROOT / "models/crs_pointercad").glob("*.py"))
            ),
        )
        sources = from_rank_zero(
            rank, lambda: {name: sha(ROOT / name) for name in source_paths}
        )
        metadata = {
            "checkpoint_format": FORMAT,
            "representation": "pointer/0.3",
            "supervision": "0.6-causal-generative",
            "pointer_objective": "single_positive_ce",
            "grammar_vocabulary_sha256": V06_GRAMMAR_SHA256,
            "b3_base_commit": selection["b3_base_commit"],
            "b3_archived_fix_commit": selection["b3_archived_fix_commit"],
            "initialization": "original pretrained Qwen2.5-VL; fresh LoRA, UV-Net, grammar, pointer, numeric and Owner heads",
            "numeric_head_profile": "v05",
            "final_root_objective": "INTEGER scalar SmoothL1(beta=1), mean over scalar sites",
            "index_sha256": from_rank_zero(rank, lambda: sha(args.selection)),
            "selection_purpose": selection["selection_purpose"],
            "stage": selection["selection_purpose"].replace("full_", "", 1),
            "seed": owner.SEED,
            "lr": args.lr,
            "epochs": args.epochs,
            "max_steps": max_steps,
            "accumulation": args.global_actions_per_update // rank.world_size,
            "global_actions_per_update": args.global_actions_per_update,
            "internal_dev_evaluation": args.internal_dev_evaluation,
            "qwen_action_batching": vars(batch_policy),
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
            "training_image_protocol": selection["training_image_protocol"],
            "fixed_validation_image_protocol": selection[
                "fixed_validation_image_protocol"
            ],
        }
        if sketch_version:
            from dataclasses import asdict

            metadata["sketch_version"] = sketch_version
            metadata["numeric_feedback"] = asdict(model.numeric_encoder.config)
            metadata["numeric_output_units"] = "SI"
            metadata["initialization_checkpoint"] = (
                str(args.initialize_from) if args.initialize_from else None
            )
            metadata["initialization"] = (
                "B+ SI heads/LoRA retained; fresh NumericEncoder"
                if args.initialize_from
                else "fresh v2 model or strict v2 resume"
            )
        if (
            getattr(args, "pointer_mode", "P0") != "P0"
            or getattr(args, "pointer_random_order", False)
            or model.gnn_candidate_context
        ):
            metadata["pointer_selection"] = {
                "mode": args.pointer_mode,
                "random_order": args.pointer_random_order,
                "gnn_candidate_context": model.gnn_candidate_context,
                "gnn_context_scale": model.gnn_context_scale,
                "objective": model.pointer_set_objective,
            }
            if model.pointer_remaining_set:
                metadata["pointer_objective"] = (
                    f"remaining_set_{model.pointer_set_objective}_with_single_ce"
                )
        if unified:
            from models.crs_pointercad.backbone_qwen35 import (
                checkpoint_payload,
                CHECKPOINT_FORMAT,
            )

            metadata.update(
                checkpoint_payload(model, list(grammar), global_step=0)["metadata"]
            )
            metadata.update(
                checkpoint_format=CHECKPOINT_FORMAT,
                initialization="fresh unified step0; no prior optimizer",
                initialization_checkpoint=str(unified),
                base_revision=bundle["metadata"]["model_revision"]["revision"],
                pointer_objective=model.unified_config["pointer"]["objective"],
                pointer_selection=model.unified_config["pointer"],
                numeric_target=model.unified_config["sketch"],
                final_root_objective="explicit role-normalized SmoothL1; no count clamp",
            )
        if metadata["owner_state_context"]["added_parameters"] != 16384:
            raise ValueError("Owner projection parameter count differs")
        if (
            args.singleton_max_input_tokens is not None
            and args.singleton_max_input_tokens < 1
        ):
            raise ValueError("singleton input limit must be positive")
        metadata["oversized_action_policy"] = {
            "policy": "zero_loss_keep_sampler_slot_v1",
            "input_measure": "actual_prepared_action_positions",
            "limit": args.singleton_max_input_tokens,
            "reason": "prepared_input_exceeds_limit",
        }
        excluded_policy, excluded_actions = None, {}
        if args.excluded_actions_json:
            if args.omit_54578_action8:
                raise ValueError(
                    "choose an explicit manifest or the legacy singleton flag"
                )
            excluded_policy, excluded_actions = load_excluded_actions(
                args.excluded_actions_json, corpus.records
            )
            metadata["training_unit_exceptions"] = excluded_policy
        elif args.omit_54578_action8:
            key = tuple(SINGLETON_EXCEPTION["identity"])
            if (
                key not in corpus.records
                or corpus.records[key].supervision["command_sha256"]
                != SINGLETON_EXCEPTION["command_sha256"]
            ):
                raise ValueError(
                    "explicit singleton exception record/command identity differs"
                )
            # Persist in checkpoint identity so a later resume cannot accidentally
            # re-enable the failed unit. Frozen selection/order metadata stay intact.
            metadata["training_unit_exception"] = dict(SINGLETON_EXCEPTION)
            excluded_actions[(key, 8)] = dict(SINGLETON_EXCEPTION)
        epoch = cursor = step = 0
        if path:
            saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if (
                sketch_version
                and saved.get("metadata", {}).get("sketch_version") == sketch_version
            ):
                # Initialization describes the start of the experiment, not each
                # resume invocation. All runtime/data/numeric settings still
                # pass the existing exact metadata identity check below.
                for key in ("initialization", "initialization_checkpoint"):
                    metadata[key] = saved["metadata"][key]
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
        exclusion_statistics = from_rank_zero(
            rank, lambda: ExclusionStatistics.from_metrics(log, step)
        )
        if rank.rank == 0:
            emit(
                log,
                {
                    "phase": "startup",
                    "stage": metadata["stage"],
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
                    "training_metrics": args.training_metrics,
                    "qwen_action_batching": vars(batch_policy),
                    "gc_freeze_configuration": freeze_config,
                    "training_unit_exception": metadata.get("training_unit_exception"),
                    "training_unit_exceptions": excluded_policy,
                    "excluded_action_count": len(excluded_actions),
                    "singleton_max_input_tokens": args.singleton_max_input_tokens,
                    "oversized_action_policy": metadata["oversized_action_policy"],
                    **exclusion_statistics.metrics(),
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
            if args.internal_dev_evaluation:

                def evaluate_development_on_zero():
                    full = current_step > 0 and current_step % updates_per_epoch == 0
                    rows = selection["development_records"][: 512 if full else 128]
                    report_path = (
                        args.output
                        / f"internal-dev-step-{current_step:08d}-records-{len(rows)}.json"
                    )
                    if report_path.exists():
                        previous = json.loads(report_path.read_text())
                        if (
                            previous.get("selection_sha256") != metadata["index_sha256"]
                            or previous.get("global_step") != current_step
                            or previous.get("internal_dev_records") != len(rows)
                            or previous.get("evaluation_split") != "internal_dev"
                            or previous.get("full_internal_dev") != full
                        ):
                            raise ValueError(
                                "existing Internal Dev report identity differs"
                            )
                        return
                    started = time.perf_counter()
                    dev = CertifiedPointerV06Corpus(
                        {**selection, "development_records": rows}, split="development"
                    )
                    try:
                        examples = owner.fixed_examples(
                            dev, {tuple(row["identity"]) for row in rows}
                        )
                        result = owner.evaluate(
                            model, dev, collator, examples, bn_batch_stats=True
                        )
                    finally:
                        dev.close()
                    report = {
                        "evaluation_split": "internal_dev",
                        "internal_dev_records": len(rows),
                        "global_step": current_step,
                        "selection_sha256": metadata["index_sha256"],
                        "checkpoint": str(args.output / f"step-{current_step:08d}.pt"),
                        "evaluation": result,
                        "full_internal_dev": full,
                    }
                    temporary = report_path.with_suffix(".tmp")
                    temporary.write_text(
                        json.dumps(report, indent=2, sort_keys=True) + "\n"
                    )
                    temporary.replace(report_path)
                    emit(
                        log,
                        {
                            "phase": "internal_dev_eval_timing",
                            "global_step": current_step,
                            "records": len(rows),
                            "seconds": time.perf_counter() - started,
                            "report": str(report_path),
                        },
                    )

                rank_zero_call(rank, evaluate_development_on_zero)

        if not path:
            checkpoint(0, 0, 0, order_for(0))
        if step == 0:
            fixed_evaluation(0)
        if step == max_steps:
            # A completed E1 report does not imply that subsequent Internal Dev
            # evaluation finished before interruption. Reuse completed reports.
            if args.internal_dev_evaluation or not from_rank_zero(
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
        timing = None
        pending_exclusions = []

        def prepare_action(action_item):
            nonlocal cached_key, sequence, visual
            key, action = action_item
            entry = excluded_action_entry(
                action_item,
                excluded_actions,
                rank=rank.rank,
                step=step + 1,
                epoch=current_epoch + 1,
                limit=args.singleton_max_input_tokens,
            )
            if entry is not None:
                pending_exclusions.append(entry)
                return None
            if key != cached_key:
                # Returning early for an oversized new record must not leave the
                # previous cached key pointing to this record's sequence.
                cached_key = visual = None
                with span(timing, "collate_images_tokenize", identity=key):
                    sequence = corpus.collate_record(key, collator)
            entry = oversized_action_entry(
                sequence,
                action_item,
                args.singleton_max_input_tokens,
                rank=rank.rank,
                epoch=current_epoch + 1,
                step=step + 1,
            )
            if entry is not None:
                pending_exclusions.append(entry)
                return None
            if key != cached_key:
                with span(timing, "frozen_vision", identity=key):
                    visual = model.encode_visual(
                        sequence.pixel_values, sequence.image_grid_thw
                    )
                cached_key = key
            pack_before = corpus._pack
            before = (
                {
                    n: getattr(pack_before, n, 0)
                    for n in ("hits", "misses", "evictions", "decoded_bytes")
                }
                if timing is not None
                else None
            )
            with span(timing, "native_state_decode", identity=key, action_index=action):
                state, brep = corpus.state_for(key, action)
            if timing is not None:
                pack_after = corpus._pack
                timing.rows[-1]["pack_counters_delta"] = {
                    n: getattr(pack_after, n, 0)
                    - (before[n] if pack_before is pack_after else 0)
                    for n in before
                }
            return (
                sequence,
                corpus.records[key].supervision,
                action,
                state,
                brep,
                visual,
            )

        # All long-lived trainer objects and restored state now exist. No
        # current training batch/autograd graph has been constructed yet.
        apply_gc_freeze(rank.rank, step, freeze_config)

        for current_epoch in range(epoch, args.epochs):
            order = order_for(current_epoch)
            for block, per_rank, next_cursor in action_blocks(
                order, args.global_actions_per_update, rank.world_size, cursor
            ):
                model.train()
                local_actions = per_rank[rank.rank]
                torch.cuda.synchronize(device)
                timing = timing_for(step + 1, rank.rank, device)
                train_started = time.perf_counter()
                pending_exclusions.clear()
                try:
                    update = action_optimizer_update(
                        train_module,
                        model,
                        optimizer,
                        scheduler,
                        local_actions,
                        prepare=prepare_action,
                        policy=batch_policy,
                        world_size=rank.world_size,
                        global_action_count=len(block),
                        device=device,
                        timing=timing,
                    )
                    torch.cuda.synchronize(device)
                except Exception:
                    if timing is not None:
                        timing.publish(
                            local_actions=local_actions,
                            status="failed",
                            local_update_seconds=time.perf_counter() - train_started,
                        )
                    raise
                local_train_seconds = time.perf_counter() - train_started
                with span(timing, "update_max_rank_collective"):
                    train_seconds = max_rank_seconds(local_train_seconds, rank, device)
                if timing is not None:
                    timing.publish(
                        local_actions=local_actions,
                        status="complete",
                        local_update_seconds=local_train_seconds,
                        max_rank_update_seconds=train_seconds,
                        local_forwards=update["local_forwards"],
                        schedule_forwards=update["schedule_forwards"],
                        idle_forwards=update["idle_forwards"],
                        fallback_reasons=update["fallback_reasons"],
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
                (
                    loss_sum,
                    global_count,
                    owner_gradient_ranks,
                    batched,
                    fallback,
                    singletons,
                    excluded,
                ) = global_sum(
                    (
                        update["loss_sum"],
                        len(local_actions),
                        owner_active,
                        update["batched_actions"],
                        update["fallback_actions"],
                        update["singleton_actions"],
                        update["excluded_actions"],
                    ),
                    rank,
                    device,
                )
                if int(global_count) != len(block):
                    raise ValueError(
                        "rank action accounting differs from the global optimizer block"
                    )
                exclusion_events = []
                if excluded:
                    gathered = [None] * rank.world_size
                    if rank.world_size > 1:
                        dist.all_gather_object(gathered, pending_exclusions)
                    else:
                        gathered[0] = pending_exclusions
                    exclusion_events = [
                        event for events in gathered for event in events
                    ]
                    if len(exclusion_events) != int(excluded):
                        raise ValueError(
                            "excluded Action events differ from zero-loss slot count"
                        )
                exclusion_statistics.commit(exclusion_events)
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
                            "qwen_batched_actions": int(batched),
                            "qwen_fallback_actions": int(fallback),
                            "qwen_singleton_actions": int(singletons),
                            "explicitly_excluded_actions": int(excluded),
                            "automatically_excluded_actions": sum(
                                e["reason"] == "prepared_input_exceeds_limit"
                                for e in exclusion_events
                            ),
                            "historically_excluded_actions": sum(
                                e["reason"] == "historical_explicit_exception"
                                for e in exclusion_events
                            ),
                            "excluded_action_events": exclusion_events,
                            **exclusion_statistics.metrics(),
                            "supervised_actions": len(block) - int(excluded),
                            "qwen_schedule_forwards_per_rank": update[
                                "schedule_forwards"
                            ],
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sketch-version", choices=("sketch-v2.1",))
    parser.add_argument("--numeric-feedback-length-scale", type=float, default=0.1)
    parser.add_argument(
        "--initialize-from",
        type=Path,
        help="v2 weight-only initialization; fresh optimizer/schedule",
    )
    parser.add_argument("--require-full-selection", action="store_true")
    parser.add_argument(
        "--pointer-mode", choices=("P0", "P1", "P2", "P3"), default="P0"
    )
    parser.add_argument("--pointer-random-order", action="store_true")
    parser.add_argument(
        "--pointer-set-objective", choices=("bce", "softmax"), default="bce"
    )
    parser.add_argument("--gnn-candidate-context", action="store_true")
    parser.add_argument("--gnn-context-scale", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--global-actions-per-update", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-wall-seconds", type=float, default=None)
    parser.add_argument(
        "--training-metrics",
        choices=("full", "loss"),
        default="full",
        help="loss skips unused action diagnostics; fixed E1 metrics are always complete",
    )
    parser.add_argument(
        "--internal-dev-evaluation",
        action="store_true",
        help="at E1 boundaries evaluate first 128 Internal Dev records, all 512 at epoch ends",
    )
    parser.add_argument(
        "--batch-actions",
        type=int,
        choices=(1, 2),
        default=1,
        help="opt-in Qwen-only Batch2; Native/BN and losses remain action-local",
    )
    parser.add_argument(
        "--batch-max-padded-tokens",
        type=int,
        default=2304,
        help="pair size 2*max(action Qwen positions); oversized pairs run sequentially",
    )
    parser.add_argument(
        "--batch-max-native-entities",
        type=int,
        default=1024,
        help="pair sum of faces+edges+loose edges; a guard, not a full-dataset memory guarantee",
    )
    parser.add_argument(
        "--omit-54578-action8",
        action="store_true",
        help="explicit zero-loss slot for the certified 329808-token Sketch; order/denominator preserved",
    )
    parser.add_argument(
        "--excluded-actions-json",
        type=Path,
        help="explicit frozen Action allowlist; zero loss with unchanged sampler slots/denominator",
    )
    parser.add_argument(
        "--singleton-max-input-tokens",
        type=int,
        default=128000,
        help="exclude only measured over-limit Actions before forward; keep zero-loss sampler slots",
    )
    parser.add_argument(
        "--unified-initialization",
        type=Path,
        help="immutable Qwen3.5 unified step0; fresh optimizer for new runs",
    )
    parser.add_argument(
        "--unified-config",
        type=Path,
        help="explicit primary/control contract; same step0 tensors",
    )
    parser.add_argument(
        "--numeric-role-overrides",
        type=Path,
        help="explicit calibration decision, recorded in checkpoint",
    )
    args = parser.parse_args()
    run(args, RankConfig.from_env(), time.perf_counter())


if __name__ == "__main__":
    main()
