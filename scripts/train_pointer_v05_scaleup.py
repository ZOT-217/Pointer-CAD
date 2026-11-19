#!/usr/bin/env python3
"""Manual, single-GPU B4 v0.5 CE scale-up over certified B3 shards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoProcessor

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    Stage2QwenCollator,
    training_action_loss,
)
from models.crs_pointercad.action_order import order_digest
from models.crs_pointercad.brep_bridge import FrozenCandidateKey
from models.crs_pointercad.fixed_eval_v05 import fixed_slot_ranking
from scripts.pointer_v05_scaleup_common import (
    INDEX,
    MODEL,
    ROOT,
    ShardedCorpus,
    load,
    sha,
    stage_records,
    validate_index,
)
from scripts import pointer_v05_train2k_data as train2k_data
from scripts.train_pointer_v05_vlm import (
    gradient_report,
    trainable_digest,
    verify_resume_state,
)
import scripts.train_provisional_v2_vlm as legacy
from scripts import pointer_v05_continuation as continuation_state


SEED = 20261016
CHECKPOINT = "pointer-v05-b4-scaleup-ce-v1"


@contextmanager
def preserve_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_states)


def emit(path, payload):
    line = json.dumps(payload, sort_keys=True)
    with path.open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def gpu_utilization():
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.splitlines()[0]
        utilization, used_mib = (int(value.strip()) for value in output.split(","))
        return {
            "utilization_percent_snapshot": utilization,
            "memory_used_mib_snapshot": used_mib,
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"status": "unavailable"}


def action_order(corpus, keys, epoch):
    keys = sorted(keys)
    random.Random(SEED + epoch).shuffle(keys)
    return [
        (key, boundary["action_index"])
        for key in keys
        for boundary in corpus.records[key].supervision["command"]["action_boundaries"]
    ]


def micro_order(micro, epoch):
    rows = [
        (tuple(item["identity"]), item["action_index"]) for item in micro["actions"]
    ]
    random.Random(SEED + epoch).shuffle(rows)
    return rows


def fixed_examples(corpus, keys):
    """Two fixed actions per record where possible: finishing EDGE and a non-EDGE signal."""
    result = []
    for key in sorted(keys):
        supervision = corpus.records[key].supervision
        pointers = supervision["pointer_targets"]
        by_action = defaultdict(list)
        for row in pointers:
            by_action[row["action_index"]].append(row)
        actions = supervision["command"]["action_boundaries"]
        scored = []
        for boundary in actions:
            i = boundary["action_index"]
            rows = by_action[i]
            kinds = Counter(row["kind"] for row in rows)
            ordinary = (
                kinds["EDGE"]
                if supervision["command"]["operations"][i]
                in {"FilletFeature", "ChamferFeature"}
                and 1 <= kinds["EDGE"] <= 31
                else 0
            )
            scored.append((i, rows, kinds, ordinary))
        primary = max(
            scored, key=lambda item: (item[3] > 0, item[3], len(item[1]), -item[0])
        )
        result.append((key, primary[0]))
        other = [
            item
            for item in scored
            if item[0] != primary[0]
            and any(item[2][kind] for kind in ("FACE", "BODY", "PROFILE"))
        ]
        if other:
            secondary = max(
                other,
                key=lambda item: (
                    item[2]["FACE"] > 0,
                    sum(item[2][kind] > 0 for kind in ("FACE", "BODY", "PROFILE")),
                    sum(item[2][kind] for kind in ("FACE", "BODY", "PROFILE")),
                    -item[0],
                ),
            )
            result.append((key, secondary[0]))
    return result


def feature_peers(source, supervision, brep):
    if source["kind"] not in {"EDGE", "FACE"}:
        return []
    bank = supervision["candidate_banks"][source["candidate_bank"]]["candidates"]
    alignment = brep.alignment()

    def features(candidate):
        location = alignment.get(FrozenCandidateKey.from_dict(candidate["key"]))
        if location is None:
            return None
        kind, i = location
        if kind == "FACE":
            return brep.face_features[i]
        if kind == "EDGE":
            return brep.edge_features[i]
        if kind == "LOOSE_EDGE":
            return brep.loose_edge_features[i]
        return None

    target = features(bank[source["target_index"]])
    if target is None:
        return []
    return [
        i
        for i, candidate in enumerate(bank)
        if i != source["target_index"]
        and (peer := features(candidate)) is not None
        and np.array_equal(target, peer)
    ]


@contextmanager
def uvnet_bn_batch_stats(model, enabled):
    if not enabled:
        yield
        return
    layers = [
        module
        for module in model.brep.modules()
        if isinstance(
            module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
        )
    ]
    if not layers:
        raise ValueError("UV-Net has no BatchNorm layers")
    saved = [
        (buffer, buffer.detach().clone())
        for module in layers
        for buffer in module.buffers(recurse=False)
    ]
    for module in layers:
        module.train()
    try:
        selected = {id(module) for module in layers}
        if any(
            module.training for module in model.modules() if id(module) not in selected
        ):
            raise RuntimeError("BN comparison enabled a non-BatchNorm module")
        yield
    finally:
        with torch.no_grad():
            for buffer, original in saved:
                buffer.copy_(original)
        for module in layers:
            module.eval()


def evaluate(
    model, corpus, collator, examples, *, save_slots=False, bn_batch_stats=False
):
    model.eval()
    groups = defaultdict(lambda: Counter())
    slots = []
    totals = Counter()
    cached_key, sequence, visual = None, None, None
    with preserve_rng(), torch.no_grad(), uvnet_bn_batch_stats(model, bn_batch_stats):
        for key, action in examples:
            if key != cached_key:
                sequence = corpus.collate_record(key, collator)
                visual = model.encode_visual(
                    sequence.pixel_values, sequence.image_grid_thw
                )
                cached_key = key
            record = corpus.records[key]
            state, brep = corpus.state_for(key, action)
            loss, metrics, details = training_action_loss(
                model,
                sequence,
                record.supervision,
                action,
                state,
                brep,
                visual_features=visual,
                return_details="rankings",
            )
            totals["actions"] += 1
            totals["loss_sum"] += float(loss)
            totals["grammar_correct"] += metrics["grammar_stats"]["correct"]
            totals["grammar_tokens"] += metrics["grammar_stats"]["tokens"]
            totals["scalar_absolute_error_sum"] += metrics["scalar_stats"][
                "absolute_error_sum"
            ]
            totals["scalar_components"] += metrics["scalar_stats"]["components"]
            totals["record_absolute_error_sum"] += sum(
                v["absolute_error_sum"] for v in metrics["record_stats"].values()
            )
            totals["record_components"] += sum(
                v["components"] for v in metrics["record_stats"].values()
            )
            sources = [
                p
                for p in record.supervision["pointer_targets"]
                if p["action_index"] == action
            ]
            if len(sources) != len(details["pointer"]):
                raise ValueError("evaluation pointer slot count mismatch")
            list_counts = Counter(
                (s["kind"], re.sub(r"\[\d+\]", "[]", s["field"])) for s in sources
            )
            previous = defaultdict(list)
            for slot, (source, logits) in enumerate(zip(sources, details["pointer"])):
                result = fixed_slot_ranking(logits, source["target_index"])
                path = (source["kind"], re.sub(r"\[\d+\]", "[]", source["field"]))
                bank = record.supervision["candidate_banks"][source["candidate_bank"]][
                    "candidates"
                ]
                duplicate = bool(feature_peers(source, record.supervision, brep))
                operation = record.supervision["command"]["operations"][action]
                predicted = result["predicted_index"]
                bank_bucket = (
                    "1-8"
                    if len(bank) <= 8
                    else "9-32"
                    if len(bank) <= 32
                    else "33-128"
                    if len(bank) <= 128
                    else ">128"
                )
                list_bucket = (
                    "1"
                    if list_counts[path] == 1
                    else "2-7"
                    if list_counts[path] < 8
                    else "8-31"
                    if list_counts[path] < 32
                    else "32+"
                )
                identity_bucket = "duplicate" if duplicate else "unique"
                group_names = (
                    "all",
                    "type:" + source["kind"],
                    "identity:" + identity_bucket,
                    "bank:" + bank_bucket,
                    "list:" + list_bucket,
                    "family:" + operation,
                    "finishing:"
                    + str(operation in {"FilletFeature", "ChamferFeature"}),
                )
                if source["kind"] == "EDGE":
                    group_names += (
                        "EDGE/identity:" + identity_bucket,
                        "EDGE/bank:" + bank_bucket,
                        "EDGE/list:" + list_bucket,
                    )
                if (
                    source["kind"] == "EDGE"
                    and operation in {"FilletFeature", "ChamferFeature"}
                    and list_counts[path] <= 31
                    and len(bank) > 1
                    and not duplicate
                ):
                    group_names += ("ordinary_unique_EDGE",)
                for name in group_names:
                    metric = groups[name]
                    metric["slots"] += 1
                    metric["strict_top1"] += result["strict_top1"]
                    metric["inclusive_top1"] += result["inclusive_top1"]
                    metric["tie_aware_mrr_sum"] += result["tie_aware_mrr"]
                    if result["margin"] is not None:
                        metric["margin_sum"] += result["margin"]
                        metric["margin_slots"] += 1
                    metric["random_top1_sum"] += 1.0 / len(bank)
                    metric["wrong_owner_top1"] += (
                        bank[predicted]["key"]["owner"]
                        != bank[source["target_index"]]["key"]["owner"]
                    )
                    metric["repeated_prediction"] += predicted in previous[path]
                previous[path].append(predicted)
                if save_slots or (not result["strict_top1"] and len(slots) < 64):
                    slots.append(
                        {
                            "identity": key,
                            "action": action,
                            "slot": slot,
                            "kind": source["kind"],
                            "field": source["field"],
                            "bank": len(bank),
                            "gt_index": source["target_index"],
                            "predicted_index": predicted,
                            "target_owner": bank[source["target_index"]]["key"][
                                "owner"
                            ],
                            "predicted_owner": bank[predicted]["key"]["owner"],
                            "duplicate_feature": duplicate,
                            "candidate_logits": logits.tolist() if save_slots else None,
                            **result,
                        }
                    )
            del loss, metrics, details, state, brep
    summary = {
        name: {
            **dict(row),
            "tie_aware_mrr": row["tie_aware_mrr_sum"] / row["slots"],
            "mean_margin": row["margin_sum"] / row["margin_slots"]
            if row["margin_slots"]
            else None,
            "matched_uniform_random_top1_expectation": row["random_top1_sum"]
            / row["slots"],
        }
        for name, row in groups.items()
    }
    result = {
        "teacher_forced": True,
        "model_mode": "eval_uvnet_bn_batch_stats" if bn_batch_stats else "eval",
        "native_autocast": "bf16",
        "actions": totals["actions"],
        "mean_action_loss": totals["loss_sum"] / max(1, totals["actions"]),
        "grammar_accuracy": totals["grammar_correct"]
        / max(1, totals["grammar_tokens"]),
        "scalar_mae": totals["scalar_absolute_error_sum"]
        / max(1, totals["scalar_components"]),
        "record_mae": totals["record_absolute_error_sum"]
        / max(1, totals["record_components"]),
        "groups": summary,
        "error_examples": slots,
    }
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("microfit", "pilot128", "train512", "train2k"),
        required=True,
    )
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument(
        "--eval-steps",
        type=int,
        nargs="*",
        default=[],
        help="Additional fixed E1 boundaries, e.g. the step-622 scaling reference",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-wall-seconds", type=float, default=21600)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--train2k-selection",
        type=Path,
        help="Frozen AOSS sample-centric record selection for the Train2K stage",
    )
    parser.add_argument(
        "--continuation-config",
        type=Path,
        help="Explicit, pinned Pilot128 step-622 to step-933 continuation",
    )
    parser.add_argument(
        "--owner-state-context",
        action="store_true",
        help="Fresh Pilot128, Train512 or Train2K EDGE owner Body context treatment",
    )
    args = parser.parse_args()
    continuation = (
        continuation_state.load_config(args.continuation_config)
        if args.continuation_config
        else None
    )
    if args.owner_state_context and (
        args.stage not in {"pilot128", "train512", "train2k"} or continuation
    ):
        raise ValueError(
            "owner-state context requires fresh Pilot128, Train512 or Train2K training"
        )
    if args.stage == "train2k" and args.train2k_selection is None:
        raise ValueError("Train2K requires its frozen sample-centric selection")
    if continuation:
        continuation_state.validate_arguments(args, continuation)
        if args.resume is None:
            args.resume = Path(continuation["parent_checkpoint"])
    primary_bn_batch_stats = args.stage == "pilot128" or args.owner_state_context
    invocation_started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "B4 training/evaluation requires a user-launched CUDA allocation"
        )
    if args.epochs <= 0 or args.max_steps <= 0 or args.accumulation <= 0:
        raise ValueError("invalid training budget")
    if args.eval_every <= 0 or any(
        not 0 <= step <= args.max_steps for step in args.eval_steps
    ):
        raise ValueError("invalid fixed E1 schedule")
    index = validate_index()
    validation_ids = {
        tuple(row["identity"]) for row in index["records"] if row["phase"] == "heldout"
    }
    train2k_selection = None
    if args.stage == "train2k":
        train2k_selection = train2k_data.validate_selection(
            load(args.train2k_selection), validation_ids=validation_ids
        )
        train_ids = {tuple(row["identity"]) for row in train2k_selection["records"]}
        fixed_train_ids = set(map(tuple, train2k_selection["fit_record_identities"]))
    else:
        train_ids = stage_records(index, args.stage)
        fixed_train_ids = (
            train_ids
            if args.stage != "train512"
            else {
                tuple(row["identity"])
                for row in index["records"]
                if row["phase"] == "pilot128"
            }
        )
    if train_ids & validation_ids:
        raise ValueError("train/validation overlap")
    micro = (
        load(ROOT / "config/pointer_v05_scaleup/microfit.json")
        if args.stage == "microfit"
        else None
    )
    required = (
        train_ids
        if args.stage == "microfit"
        else validation_ids
        if args.stage == "train2k"
        else train_ids | validation_ids
    )
    random.seed(SEED)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    if (
        args.owner_state_context
        and args.mode == "train"
        and args.resume is None
        and (
            (args.output / "metrics.jsonl").exists()
            or any(args.output.glob("step-*.pt"))
        )
    ):
        raise ValueError("owner-state context outputs already exist; use --resume")
    if args.stage == "train2k":
        corpus = train2k_data.Train2KCorpus(train2k_selection)
        evaluation_corpus = ShardedCorpus(
            index, validation_ids, args.output, read_only=False
        )
    else:
        corpus = ShardedCorpus(
            index, required, args.output, read_only=bool(continuation)
        )
        evaluation_corpus = corpus

    def close_corpora():
        corpus.close()
        if evaluation_corpus is not corpus:
            evaluation_corpus.close()

    first = corpus.records[next(iter(sorted(train_ids or required)))].supervision
    grammar = {token: i for i, token in enumerate(first["grammar_vocabulary"])}
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    order_for = (
        (lambda e: micro_order(micro, e))
        if micro
        else (lambda e: action_order(corpus, train_ids, e))
    )
    val_examples = [] if micro else fixed_examples(evaluation_corpus, validation_ids)
    train_examples = (
        micro_order(micro, 0) if micro else fixed_examples(corpus, fixed_train_ids)
    )
    scale_budget = None
    if args.stage in {"train512", "train2k"} and args.owner_state_context:
        actions_per_epoch = len(order_for(0))
        updates_per_epoch = (
            actions_per_epoch + args.accumulation - 1
        ) // args.accumulation
        if args.max_steps != args.epochs * updates_per_epoch:
            raise ValueError(
                f"{args.stage} max-steps must cover the requested complete epochs"
            )
        scale_budget = {
            "distinct_records": len(train_ids),
            "actions_per_epoch": actions_per_epoch,
            "pointer_targets_per_epoch": sum(
                len(corpus.records[key].supervision["pointer_targets"])
                for key in train_ids
            ),
            "optimizer_updates_per_epoch": updates_per_epoch,
            "fixed_train_records": len(fixed_train_ids),
            "eval_every": args.eval_every,
            "extra_eval_steps": sorted(set(args.eval_steps)),
            "eval_uvnet_bn_batch_stats": primary_bn_batch_stats,
        }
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
        edge_owner_context=args.owner_state_context,
    ).to(torch.device("cuda"))
    model.base_model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    parent_resume = bool(
        continuation
        and args.resume.resolve() == Path(continuation["parent_checkpoint"]).resolve()
    )
    if continuation and not parent_resume:
        scheduler = continuation_state.constant_scheduler(optimizer, continuation)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=continuation["start_step"] if continuation else args.max_steps,
        )
    shards = {name: sha(MODEL / name) for name in legacy.BASE_SHARDS}
    if shards != legacy.BASE_SHARDS:
        raise ValueError("Qwen backbone differs from accepted baseline")
    metadata = {
        "checkpoint_format": CHECKPOINT,
        "representation": "pointer/0.2",
        "supervision": "0.5-causal-targets",
        "pointer_objective": "single_positive_ce",
        "index_sha256": sha(args.train2k_selection)
        if train2k_selection
        else sha(INDEX),
        "stage": args.stage,
        "seed": SEED,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "accumulation": args.accumulation,
        "world_size": 1,
        "validation_actions_sha256": order_digest(val_examples),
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
        "source_sha256": {
            name: sha(ROOT / name)
            for name in (
                "scripts/train_pointer_v05_scaleup.py",
                "scripts/pointer_v05_scaleup_common.py",
                "scripts/train_provisional_v2_vlm.py",
                "scripts/train_pointer_v05_vlm.py",
                *(
                    str(path.relative_to(ROOT))
                    for path in sorted((ROOT / "models/crs_pointercad").glob("*.py"))
                ),
            )
        },
    }
    if train2k_selection:
        metadata["source_sha256"]["scripts/pointer_v05_train2k_data.py"] = sha(
            ROOT / "scripts/pointer_v05_train2k_data.py"
        )
        metadata["train2k_data"] = {
            "selection_sha256": sha(args.train2k_selection),
            "training_image_protocol": train2k_selection["training_image_protocol"],
            "fixed_validation_image_protocol": "legacy Arrow image_0..image_7",
            "fixed_validation_index_sha256": sha(INDEX),
        }
    if args.owner_state_context:
        metadata["owner_state_context"] = {
            "feature": "pre-action owner BODY candidate embedding: pooled Native faces, active, relative age, predecessor count",
            "fusion": "EDGE scoring key + zero-initialized bias-free Linear(128,128); original Native EDGE feedback",
            "added_parameters": sum(
                p.numel() for p in model.edge_owner_context.parameters()
            ),
        }
    if scale_budget:
        metadata[f"{args.stage}_budget"] = scale_budget
    elif args.eval_steps:
        metadata["extra_eval_steps"] = sorted(set(args.eval_steps))
    runtime_metadata = metadata
    if continuation:
        extra_sources = (
            "scripts/pointer_v05_continuation.py",
            "config/pointer_v05_scaleup_acp.sh",
            str(args.continuation_config.resolve().relative_to(ROOT)),
        )
        metadata = continuation_state.continuation_metadata(
            runtime_metadata,
            continuation,
            order_digest(train_examples),
            {name: sha(ROOT / name) for name in extra_sources},
        )
    epoch, cursor, step = 0, 0, 0
    restoration = None
    path = args.checkpoint if args.mode == "evaluate" else args.resume
    if args.mode == "evaluate" and path is None:
        raise ValueError("evaluation requires --checkpoint")
    if path:
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        epoch = int(saved["epoch"])
        resume_order = order_for(min(epoch, args.epochs - 1))
        if parent_resume:
            continuation_state.validate_parent(
                saved, runtime_metadata, continuation, order_digest(resume_order)
            )
        resume_metadata = saved["metadata"] if parent_resume else metadata
        epoch, cursor, step = legacy.resume(
            path, model, optimizer, scheduler, resume_metadata, resume_order, 0
        )
        restoration = verify_resume_state(
            saved, model, optimizer, scheduler, cursor, step, resume_order
        )
        if parent_resume:
            scheduler = continuation_state.constant_scheduler(
                optimizer, continuation, from_parent=True
            )
            epoch, cursor = continuation["parent_epochs"], 0
        del saved
        if continuation:
            continuation_state.validate_position(
                epoch, cursor, step, order_for(epoch), continuation
            )
            continuation_state.validate_lr(optimizer, scheduler, step, continuation)
            if parent_resume:
                # Publish the converted boundary before any metrics/evaluation;
                # a retry then restores continuation state, never a fresh optimizer.
                legacy.checkpoint(
                    args.output / f"step-{step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    metadata,
                    epoch,
                    cursor,
                    step,
                    order_for(epoch),
                    0,
                    1,
                )
    if args.mode == "evaluate":
        report = {
            "checkpoint": str(path),
            "step": step,
            "stage": args.stage,
            "train": evaluate(
                model,
                corpus,
                collator,
                train_examples,
                save_slots=args.stage == "microfit",
                bn_batch_stats=primary_bn_batch_stats,
            ),
            "validation": evaluate(
                model,
                evaluation_corpus,
                collator,
                val_examples,
                bn_batch_stats=primary_bn_batch_stats,
            )
            if val_examples
            else None,
        }
        destination = args.output / f"fixed-eval-step-{step:08d}.json"
        destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"evaluation": str(destination), "step": step}))
        close_corpora()
        return
    log = args.output / "metrics.jsonl"
    emit(
        log,
        {
            "phase": "startup",
            "stage": args.stage,
            "train_records": len(train_ids),
            "validation_records": len(validation_ids) if val_examples else 0,
            "actions_per_epoch": len(order_for(0)),
            "fixed_validation_actions": len(val_examples),
            f"{args.stage}_budget": scale_budget,
            "fresh_trainable_sha256": trainable_digest(model) if not path else None,
            "checkpoint_resume": str(path) if path else None,
            "continuation": continuation,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "device": str(torch.cuda.get_device_properties(0)),
        },
    )
    if path:
        emit(
            log,
            {
                "phase": "resume_state",
                "status": "EXACT",
                "epoch": epoch,
                "cursor": cursor,
                "global_step": step,
                "verification": restoration,
                "parent_to_continuation": parent_resume,
            },
        )

    def fixed_evaluation(current_step):
        atomic_report = bool(continuation or args.owner_state_context)
        report = (
            continuation_state.read_evaluation(args.output, current_step, metadata)
            if atomic_report
            else None
        )
        if report is None:
            train = evaluate(
                model,
                corpus,
                collator,
                train_examples,
                save_slots=args.stage == "microfit",
                bn_batch_stats=primary_bn_batch_stats,
            )
            validation = (
                evaluate(
                    model,
                    evaluation_corpus,
                    collator,
                    val_examples,
                    bn_batch_stats=primary_bn_batch_stats,
                )
                if val_examples
                else None
            )
            if atomic_report:
                report = continuation_state.publish_evaluation(
                    args.output, current_step, metadata, train, validation
                )
            else:
                report = {
                    "phase": "fixed_eval",
                    "global_step": current_step,
                    "train": train,
                    "validation": validation,
                }
        # Atomic JSON is authoritative if interrupted before this log append.
        emit(log, report)

    if args.owner_state_context:
        if step > args.max_steps:
            raise ValueError(
                "owner-state context checkpoint exceeds the training budget"
            )
        if not path:
            random.seed(SEED)
            torch.manual_seed(SEED)
            legacy.checkpoint(
                args.output / "step-00000000.pt",
                model,
                optimizer,
                scheduler,
                metadata,
                0,
                0,
                0,
                order_for(0),
                0,
                1,
            )
        if step == 0:
            fixed_evaluation(0)
        if step == args.max_steps:
            if epoch != args.epochs - 1 or cursor != len(order_for(epoch)):
                raise ValueError(
                    "completed owner-state context checkpoint has the wrong action cursor"
                )
            fixed_evaluation(step)
            emit(log, {"phase": "complete", "global_step": step})
            close_corpora()
            return
        if (
            path
            and step > 0
            and (
                step % args.eval_every == 0
                or step in args.eval_steps
                or cursor == len(order_for(epoch))
            )
        ):
            # A checkpoint is published before E1. Finish a preempted scheduled
            # evaluation before advancing, reusing an already atomic report.
            fixed_evaluation(step)
    elif not path:
        random.seed(SEED)
        torch.manual_seed(SEED)
        emit(
            log,
            {
                "phase": "fixed_initial",
                "train": evaluate(
                    model,
                    corpus,
                    collator,
                    train_examples,
                    save_slots=args.stage == "microfit",
                    bn_batch_stats=primary_bn_batch_stats,
                ),
                "validation": evaluate(
                    model,
                    corpus,
                    collator,
                    val_examples,
                    bn_batch_stats=primary_bn_batch_stats,
                )
                if val_examples
                else None,
            },
        )
    signal.signal(signal.SIGTERM, legacy.request_stop)
    signal.signal(signal.SIGINT, legacy.request_stop)

    if continuation:
        if step in continuation["evaluation_steps"]:
            fixed_evaluation(step)
        if step == args.max_steps:
            emit(
                log,
                {
                    "phase": "complete",
                    "global_step": step,
                    "additional_optimizer_steps": step - continuation["start_step"],
                },
            )
            close_corpora()
            return
    cached_key, sequence, visual = None, None, None
    for e in range(epoch, args.epochs):
        order = order_for(e)
        while cursor < len(order):
            block = order[cursor : cursor + args.accumulation]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            action_started = time.perf_counter()
            image_seconds = 0.0
            native_seconds = 0.0
            for key, action in block:
                if key != cached_key:
                    before = time.perf_counter()
                    sequence = corpus.collate_record(key, collator)
                    visual = model.encode_visual(
                        sequence.pixel_values, sequence.image_grid_thw
                    )
                    cached_key = key
                    image_seconds += time.perf_counter() - before
                before = time.perf_counter()
                state, brep = corpus.state_for(key, action)
                native_seconds += time.perf_counter() - before
                loss, metrics = training_action_loss(
                    model,
                    sequence,
                    corpus.records[key].supervision,
                    action,
                    state,
                    brep,
                    visual_features=visual,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite action loss")
                (loss / len(block)).backward()
                losses.append(float(loss.detach()))
                del loss, metrics, state, brep
            gradients = gradient_report(model)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            cursor += len(block)
            step += 1
            if continuation:
                continuation_state.validate_position(
                    e, cursor, step, order, continuation
                )
                continuation_state.validate_lr(optimizer, scheduler, step, continuation)
            stop = bool(
                legacy._STOP
                or step >= args.max_steps
                or time.perf_counter() - invocation_started
                >= args.max_wall_seconds - 900
            )
            eval_due = (
                step in continuation["evaluation_steps"]
                if continuation
                else (
                    step % args.eval_every == 0
                    or step in args.eval_steps
                    or stop
                    or cursor == len(order)
                )
            )
            if (
                step % args.checkpoint_every == 0
                or stop
                or cursor == len(order)
                or eval_due
            ):
                legacy.checkpoint(
                    args.output / f"step-{step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    metadata,
                    e,
                    cursor,
                    step,
                    order,
                    0,
                    1,
                )
            emit(
                log,
                {
                    "phase": "optimizer",
                    "stage": args.stage,
                    "epoch": e + 1,
                    "global_step": step,
                    "cursor": cursor,
                    "mean_action_loss": sum(losses) / len(losses),
                    "learning_rates": [group["lr"] for group in optimizer.param_groups],
                    "gradients": gradients,
                    "seconds_per_action": (time.perf_counter() - action_started)
                    / len(block),
                    "image_load_and_encode_seconds": image_seconds,
                    "native_load_seconds": native_seconds,
                    "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
                    "gpu": gpu_utilization()
                    if step % args.checkpoint_every == 0
                    else None,
                },
            )
            if eval_due:
                fixed_evaluation(step)
                cached_key, sequence, visual = None, None, None
            if stop:
                if continuation and step == args.max_steps:
                    emit(
                        log,
                        {
                            "phase": "complete",
                            "global_step": step,
                            "additional_optimizer_steps": step
                            - continuation["start_step"],
                        },
                    )
                elif args.owner_state_context and step == args.max_steps:
                    emit(log, {"phase": "complete", "global_step": step})
                close_corpora()
                return
        cursor = 0
    close_corpora()


if __name__ == "__main__":
    main()
