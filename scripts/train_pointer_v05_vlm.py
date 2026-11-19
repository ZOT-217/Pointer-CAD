#!/usr/bin/env python3
"""Bounded certified Pointer v0.5 training entry. No release discovery/replay.

Use --dry-run for CPU release/image/bank checks. B4's engineering smoke uses
eleven records and two optimizer steps. A 32-record run needs a separately
admitted B3 release and explicit user authorization.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoProcessor
from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    CertifiedPointerV05Corpus,
    CandidateView,
    PointerType,
    Stage2QwenCollator,
    training_action_loss,
)
from models.crs_pointercad.native_v05 import canonical_digest, file_sha, require
from models.crs_pointercad.training_v05 import action_inputs_v05
from models.crs_pointercad.action_order import order_digest
import scripts.train_provisional_v2_vlm as legacy

CHECKPOINT = "pointer-v05-certified-vlm-checkpoint-v1"
CHAMFER_OUTLIER = (("zero2cad100k-train", "sample-00212", "000", "v000"), 4)


def emit(path, value):
    line = json.dumps(value, sort_keys=True)
    with path.open("a") as output:
        output.write(line + "\n")
    print(line, flush=True)


def gradient_report(model):
    report = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = "language_lora" if "lora_" in name else ".".join(name.split(".")[:2])
        item = report.setdefault(
            group,
            {
                "trainable_parameters": 0,
                "gradient_parameters": 0,
                "nonzero_gradient_parameters": 0,
                "gradient_l1": 0.0,
            },
        )
        item["trainable_parameters"] += parameter.numel()
        if parameter.grad is not None:
            require(
                bool(torch.isfinite(parameter.grad).all()),
                "nonfinite trainable gradient",
            )
            item["gradient_parameters"] += parameter.numel()
            active = int(torch.count_nonzero(parameter.grad))
            item["nonzero_gradient_parameters"] += active
            item["gradient_l1"] += float(parameter.grad.abs().sum())
    return report


def trainable_digest(model):
    """Compare the exact initialized trainable state across controlled runs."""
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            digest.update(name.encode())
            value = parameter.detach().cpu().contiguous()
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def certified_action_order(corpus, exclude_chamfer_outlier=False):
    order = [
        (key, action["action_index"])
        for key, record in sorted(corpus.records.items())
        for action in record.supervision["command"]["action_boundaries"]
    ]
    if exclude_chamfer_outlier:
        require(
            order.count(CHAMFER_OUTLIER) == 1,
            "the pinned Chamfer action is absent or duplicated",
        )
        key, action = CHAMFER_OUTLIER
        record = corpus.records[key].supervision
        targets = [t for t in record["pointer_targets"] if t["action_index"] == action]
        require(
            record["command"]["operations"][action] == "ChamferFeature"
            and len(targets) == 444
            and all(
                t["kind"] == "EDGE"
                and len(record["candidate_banks"][t["candidate_bank"]]["candidates"])
                == 456
                for t in targets
            ),
            "pinned Chamfer diagnostic no longer matches certified release",
        )
        order.remove(CHAMFER_OUTLIER)
    return order


def verify_resume_state(saved, model, optimizer, scheduler, cursor, step, order):
    """State restoration is exact; future GPU arithmetic has a separate tolerance."""
    actual = model.state_dict()
    require(
        all(torch.equal(actual[k].cpu(), value) for k, value in saved["model"].items()),
        "model checkpoint restoration differs",
    )

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            return isinstance(right, torch.Tensor) and torch.equal(
                left.cpu(), right.cpu()
            )
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(
                equal(left[k], right[k]) for k in left
            )
        if isinstance(left, (list, tuple)):
            return len(left) == len(right) and all(
                equal(a, b) for a, b in zip(left, right)
            )
        return left == right

    require(
        equal(saved["optimizer"], optimizer.state_dict())
        and equal(saved["scheduler"], scheduler.state_dict()),
        "optimizer/scheduler restoration differs",
    )
    rng = saved["rng_by_rank"][0]
    require(
        random.getstate() == rng["python"]
        and torch.equal(torch.get_rng_state(), rng["cpu"])
        and equal(torch.cuda.get_rng_state_all(), rng["cuda"]),
        "RNG restoration differs",
    )
    require(
        cursor == saved["cursor"]
        and step == saved["global_step"]
        and saved["consumed_hash"] == order_digest(order[:cursor]),
        "streaming position restoration differs",
    )
    return {
        "model": "EXACT",
        "optimizer": "EXACT",
        "scheduler": "EXACT",
        "python_cpu_cuda_rng": "EXACT",
        "buffers": "EXACT",
        "streaming_position": "EXACT",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "certified-release",
        "corpus-root",
        "anchors",
        "b3-source",
        "verifier-python",
        "image-index",
        "image-certification",
        "arrow-root",
        "model",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-records", type=int, required=True)
    parser.add_argument(
        "--b3-compiler-commit", default="88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27"
    )
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--engineering-causality-check", action="store_true")
    parser.add_argument(
        "--exclude-444-chamfer",
        action="store_true",
        help="diagnostic only: omit certified sample-00212 action 4",
    )
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument(
        "--verified-receipt",
        type=Path,
        help="reuse a hash-pinned, previously completed B3 verification receipt",
    )
    parser.add_argument("--verified-receipt-sha256")
    args = parser.parse_args(argv)
    require(
        0 < args.expected_records <= 32
        and args.accumulation > 0
        and args.epochs > 0
        and args.max_steps > 0
        and args.checkpoint_every > 0,
        "invalid bounded run budget",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    invocation = "resume" if args.resume else "initial"
    log = args.output / (invocation + "-metrics.jsonl")
    require(
        not log.exists(), "invocation metrics already exist; use a new output directory"
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    corpus = CertifiedPointerV05Corpus(
        args.certified_release,
        corpus_root=args.corpus_root,
        anchors=args.anchors,
        b3_source=args.b3_source,
        verifier_python=args.verifier_python,
        verification_output=args.output / (invocation + "-verification.json"),
        image_index=args.image_index,
        arrow_root=args.arrow_root,
        image_certification=args.image_certification,
        accepted_b3_commit=args.b3_compiler_commit,
        verified_receipt=args.verified_receipt,
        verified_receipt_sha256=args.verified_receipt_sha256,
    )
    require(
        len(corpus) == args.expected_records,
        "certified release membership differs from explicit run size",
    )
    grammar = {
        label: i
        for i, label in enumerate(
            next(iter(corpus.records.values())).supervision["grammar_vocabulary"]
        )
    }
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    order = certified_action_order(corpus, args.exclude_444_chamfer)
    if args.dry_run:
        image_report, target_examples, counts = [], [], Counter()
        for key, record in sorted(corpus.records.items()):
            sequence = corpus.collate_record(key, collator)
            require(
                sequence.image_grid_thw.shape[0] == 8
                and sequence.visual_token_positions
                and sequence.context_position not in sequence.visual_token_positions
                and bool(sequence.attention_mask.all()),
                "invalid image preprocessing/modality mask",
            )
            image_report.append(
                {
                    "identity": key,
                    "verified_views": 8,
                    "source": corpus.images.entries[key],
                    "image_grid": sequence.image_grid_thw.tolist(),
                    "visual_tokens": len(sequence.visual_token_positions),
                    "pixel_values_shape": list(sequence.pixel_values.shape),
                }
            )
            counts.update(sequence.supervision_counts)
            for action in sequence.action_boundaries:
                state, brep = corpus.state_for(key, action.action_index)
                ids, mask, local = action_inputs_v05(sequence, action.action_index)
                for target in sequence.pointer_positions:
                    if target.action_index != action.action_index:
                        continue
                    source = record.supervision["pointer_targets"][target.source_index]
                    bank = CandidateView(state).bank(
                        PointerType("PTR_" + source["kind"])
                    )
                    require(
                        bank.index_to_external(source["target_index"]).owner
                        == source["target_candidate"]["owner"],
                        "CPU scored-bank target differs",
                    )
                if len(target_examples) < 12:
                    target_examples.extend(
                        {
                            "identity": key,
                            "channel": t.kind,
                            "atom_position": t.command_position,
                            "atom_span": [
                                sequence.token_spans[t.command_position].start,
                                sequence.token_spans[t.command_position].end,
                            ],
                            "prediction_model_position": t.model_position,
                            "prediction_action_position": local(t.model_position),
                        }
                        for t in (
                            *sequence.pointer_positions,
                            *sequence.scalar_positions,
                            *sequence.structured_record_positions,
                        )
                        if t.action_index == action.action_index
                    )
        report = {
            "certified_records": len(corpus),
            "verified_image_pairs": len(image_report),
            "multimodal_model_records": 0,
            "actions": len(order),
            "counts": dict(counts),
            "image_records": image_report,
            "pointer_alignment": "PASS",
            "examples": target_examples[:12],
        }
        (args.output / "cpu-release-report.json").write_text(
            json.dumps(report, indent=2)
        )
        emit(
            log,
            {k: v for k, v in report.items() if k not in {"image_records", "examples"}},
        )
        corpus.close()
        return
    require(
        torch.cuda.is_available(),
        "real multimodal validation requires the existing CUDA device",
    )
    device = torch.device("cuda")
    model = CRSExpandedPointerCAD(
        qwen_model=str(args.model),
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
    ).to(device)
    # One certified Sketch has 12k+ tokenizer subtokens. Recompute decoder
    # activations during backward on the existing MIG device instead of
    # retaining every layer's activations. This preserves all target tokens.
    model.base_model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * math.ceil(len(order) / args.accumulation))
    )
    shards = {name: file_sha(args.model / name) for name in legacy.BASE_SHARDS}
    require(
        shards == legacy.BASE_SHARDS, "Qwen backbone differs from verified baseline"
    )
    metadata = {
        "checkpoint_format": CHECKPOINT,
        "representation": "pointer/0.2",
        "supervision": "0.5-causal-targets",
        "release_sha256": file_sha(args.certified_release / "manifest.json"),
        "anchors_sha256": file_sha(args.anchors),
        "image_index_sha256": file_sha(args.image_index),
        "image_certification_sha256": file_sha(args.image_certification),
        "base_revision": legacy.BASE_REVISION,
        "base_shards": shards,
        "processor": {
            name: file_sha(args.model / name)
            for name in (
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "chat_template.json",
            )
        },
        "grammar_classes": list(grammar),
        "numeric_ownership": "numeric-ownership-v1",
        "record_dims": {
            k: v.out_features for k, v in model.numeric_heads.records.items()
        },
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
        "order_sha256": order_digest(order),
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "pointer_objective": "single_positive_ce",
        "excluded_action": CHAMFER_OUTLIER if args.exclude_444_chamfer else None,
        "verified_receipt_sha256": args.verified_receipt_sha256,
        "gradient_checkpointing": {"use_reentrant": False},
        "native_activation_checkpoint": "nonreentrant_preserve_running_buffers",
        "native_attention_weights": "discarded_without_materializing",
        "native_autocast": "bf16",
        "accumulation": args.accumulation,
        "world_size": 1,
        "max_steps": args.max_steps,
        "expected_records": args.expected_records,
        "source_sha256": {
            str(p.relative_to(Path(__file__).resolve().parents[1])): file_sha(p)
            for p in [
                Path(__file__).resolve(),
                *Path(__file__)
                .resolve()
                .parents[1]
                .joinpath("models/crs_pointercad")
                .glob("*.py"),
                Path(legacy.__file__).resolve(),
                Path(__file__).with_name("check_pointer_v05_release.py"),
                Path(__file__).with_name("check_pointer_v05_causality.py"),
            ]
        },
    }
    emit(
        log,
        {
            "phase": "runtime",
            "model": model.training_config(),
            "certified_records": len(corpus),
            "actions": len(order),
            "device": str(torch.cuda.get_device_properties(device)),
            "pointer_objective": "single_positive_ce",
            "excluded_action": CHAMFER_OUTLIER if args.exclude_444_chamfer else None,
            "verified_receipt_sha256": args.verified_receipt_sha256,
            "initial_trainable_sha256": trainable_digest(model)
            if not args.resume
            else None,
            "gradient_checkpointing": metadata["gradient_checkpointing"],
            "native_activation_checkpoint": metadata["native_activation_checkpoint"],
            "native_attention_weights": metadata["native_attention_weights"],
            "native_autocast": metadata["native_autocast"],
        },
    )
    epoch, cursor, step = 0, 0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        epoch, cursor, step = legacy.resume(
            args.resume, model, optimizer, scheduler, metadata, order, 0
        )
        restored = verify_resume_state(
            saved, model, optimizer, scheduler, cursor, step, order
        )
        emit(
            log,
            {
                "phase": "resume_state",
                "status": restored,
                "cursor": cursor,
                "global_step": step,
            },
        )
        del saved
    elif args.engineering_causality_check:
        from scripts.check_pointer_v05_causality import check_model_causality

        emit(
            log,
            {
                "phase": "actual_model_causality",
                "checks": check_model_causality(model, corpus, collator),
            },
        )
    model.train()
    signal.signal(signal.SIGTERM, legacy.request_stop)
    signal.signal(signal.SIGINT, legacy.request_stop)
    cached_key, sequence, visual = None, None, None
    totals = Counter()
    consumed_records = set()
    start_time = time.perf_counter()
    for e in range(epoch, args.epochs):
        while cursor < len(order):
            block = order[cursor : cursor + args.accumulation]
            optimizer.zero_grad(set_to_none=True)
            for key, action in block:
                record = corpus.records[key]
                if key != cached_key:
                    sequence = corpus.collate_record(key, collator)
                    visual = model.encode_visual(
                        sequence.pixel_values, sequence.image_grid_thw
                    )
                    cached_key = key
                state, brep = corpus.state_for(key, action)
                loss, metrics = training_action_loss(
                    model,
                    sequence,
                    record.supervision,
                    action,
                    state,
                    brep,
                    visual_features=visual,
                )
                require(bool(torch.isfinite(loss)), "nonfinite real action loss")
                (loss / len(block)).backward()
                totals.update(metrics["accounting"])
                consumed_records.add(key)
                emit(
                    log,
                    {
                        "phase": "action",
                        "epoch": e + 1,
                        "identity": key,
                        "action": action,
                        "operation": record.supervision["command"]["operations"][
                            action
                        ],
                        "loss": float(loss.detach()),
                        "channels": {
                            k: float(metrics[k].detach())
                            for k in ("grammar", "pointer", "scalar", "record", "text")
                        },
                        "accounting": metrics["accounting"],
                        "pointer": metrics["pointer_stats"],
                        "grammar": metrics["grammar_stats"],
                        "numeric": metrics["scalar_channels"],
                        "records": metrics["record_stats"],
                        "text": metrics["text_stats"],
                    },
                )
                del loss, metrics, state, brep
            gradients = gradient_report(model)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            cursor += len(block)
            step += 1
            stopping = bool(
                legacy._STOP
                or step >= args.max_steps
                or args.stop_after_step
                and step >= args.stop_after_step
            )
            if (
                step % args.checkpoint_every == 0
                or stopping
                or (e == args.epochs - 1 and cursor == len(order))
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
                    "epoch": e + 1,
                    "global_step": step,
                    "cursor": cursor,
                    "gradients": gradients,
                    "finite_backward": True,
                    "consumed_records_invocation": len(consumed_records),
                    "counts_invocation": dict(totals),
                    "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
                    "elapsed_seconds": time.perf_counter() - start_time,
                },
            )
            if stopping:
                corpus.close()
                return
        cursor = 0
    corpus.close()


if __name__ == "__main__":
    main()
