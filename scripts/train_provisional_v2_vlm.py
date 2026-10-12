#!/usr/bin/env python3
"""Action-unit provisional V2 VLM trainer; ACP launch remains manual."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from models.crs_pointercad import CRSExpandedPointerCAD, PreparedStage2Corpus, Stage2QwenCollator, frozen_grammar_vocabulary, training_action_loss
from models.crs_pointercad.action_order import action_order, logical_batches, order_digest, rank_order

FROZEN_TEXT = "Construct the CAD model."


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(corpus, provisional):
    frozen = json.loads((corpus / "manifest.json").read_text())
    index = {tuple(r[k] for k in ("dataset", "sample_id", "source_variant_id", "approved_variant_id")): r
             for r in frozen["entries"]}
    manifest = json.loads((provisional / "provisional_manifest.json").read_text())
    rows = {}
    for entry in manifest["entries"]:
        key = tuple(entry["identity"])
        source = index[key]
        supervision = json.loads((corpus / source["supervision_artifact"]).read_text())
        supervision["conditioning"] = {"text": FROZEN_TEXT, "source": "expanded9k_fixed_constant"}
        rows[key] = supervision
    return manifest, rows


def identity_metadata(args, grammar, model):
    ordered = [key for key, _ in sorted(grammar.items(), key=lambda x: x[1])]
    weights = {name: list(p.shape) for name, p in model.named_parameters() if p.requires_grad}
    return {"base_revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "base_shards": {name: sha(args.model / name) for name in ("model-00001-of-00002.safetensors",
                                                                  "model-00002-of-00002.safetensors")},
            "processor_config_sha256": {name: sha(args.model / name) for name in ("config.json", "preprocessor_config.json",
                                                                              "tokenizer_config.json", "chat_template.json")},
            "grammar_classes": ordered, "trainable_shapes": weights,
            "v2_manifest_sha256": sha(args.provisional / "provisional_manifest.json"),
            "split_sha256": sha(args.provisional / "split_manifest.json"),
            "image_index_sha256": sha(args.image_index),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")), "accumulation": args.accumulation,
            "seed": args.seed, "lr": args.lr}


def save_checkpoint(path, model, optimizer, scheduler, metadata, epoch, cursor, global_step, order_hash, rng_states):
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()
             if name in metadata["trainable_shapes"] or not name.startswith("base_model.")}
    value = {"format": "stage2-vlm-v2-provisional-checkpoint-v1", "model": state,
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "metadata": metadata, "epoch": epoch, "cursor": cursor, "global_step": global_step,
             "order_hash": order_hash, "rng_by_rank": rng_states}
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def resume(path, model, optimizer, scheduler, metadata, expected_order_hash, rank):
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value.get("format") != "stage2-vlm-v2-provisional-checkpoint-v1" or value["metadata"] != metadata:
        raise ValueError("checkpoint identity mismatch")
    if value["order_hash"] != expected_order_hash:
        raise ValueError("checkpoint data order mismatch")
    incompatible = model.load_state_dict(value["model"], strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(incompatible.missing_keys):
        raise ValueError("checkpoint trainable key mismatch")
    optimizer.load_state_dict(value["optimizer"])
    scheduler.load_state_dict(value["scheduler"])
    rng = value["rng_by_rank"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    return value["epoch"], value["cursor"], value["global_step"]


def checkpoint(path, model, optimizer, scheduler, metadata, epoch, cursor, step, order_hash, rank, world):
    local = {"python": random.getstate(), "cpu": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state_all()}
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank == 0:
        save_checkpoint(path, model, optimizer, scheduler, metadata, epoch, cursor, step, order_hash, states)
    if world > 1:
        dist.barrier()


def main():
    p = argparse.ArgumentParser()
    for name in ("corpus", "provisional", "image-index", "arrow-root", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261012)
    p.add_argument("--max-actions", type=int)
    p.add_argument("--limit-records", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--resume", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    manifest, rows = load_rows(args.corpus, args.provisional)
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    train_ids = {tuple(x) for x in split["train"]}
    grammar = frozen_grammar_vocabulary(list(rows.values()))
    entries = [row for row in manifest["entries"] if tuple(row["identity"]) in train_ids]
    if args.limit_records:
        entries = sorted(entries, key=lambda row: tuple(row["identity"]))[:args.limit_records]
    if not entries:
        raise ValueError("no admitted train actions")
    order = rank_order(action_order(entries, 0, args.seed), rank, world)
    if args.max_actions:
        order = order[:args.max_actions]
    if rank == 0:
        print(json.dumps({"supervised_action_examples_epoch0": len(order) * world,
                          "optimizer_steps_epoch0": math.ceil(len(order) / args.accumulation),
                          "order_hash": order_digest(order)}), flush=True)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("real VLM training requires CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    collator = Stage2QwenCollator(processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm")
    model = CRSExpandedPointerCAD(qwen_model=str(args.model), dtype="bf16", use_lora=True,
                                  lora_rank=8, hidden_dim=2048, pointer_dim=128,
                                  grammar_vocab_size=max(1, len(grammar)), registry_context_mode="TYPE_POOLED",
                                  use_native_brep=True).to(torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * math.ceil(len(order) / args.accumulation)))
    metadata = identity_metadata(args, grammar, model)
    corpus = PreparedStage2Corpus(args.corpus, args.provisional, arrow_image_index=args.image_index,
                                  arrow_dataset_root=args.arrow_root, native_backend="v2")
    epoch, cursor, step = 0, 0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_epoch = int(saved["epoch"])
        resume_order = rank_order(action_order(entries, resume_epoch, args.seed), rank, world)
        if args.max_actions:
            resume_order = resume_order[:args.max_actions]
        epoch, cursor, step = resume(args.resume, model, optimizer, scheduler,
                                     metadata, order_digest(resume_order) if resume_epoch < args.epochs else saved["order_hash"], rank)
    cached_key, cached_sequence, cached_visual = None, None, None
    for epoch_index in range(epoch, args.epochs):
        current = rank_order(action_order(entries, epoch_index, args.seed), rank, world)
        if args.max_actions:
            current = current[:args.max_actions]
        if len(current) % args.accumulation and world > 1:
            raise ValueError("distributed training needs full accumulation groups; set max-actions accordingly")
        model.train()
        # Workers prefetch IDs only. All pack and image I/O occurs in the rank process;
        # checkpoint cursor comes from the consumed batch, never the DataLoader iterator.
        start_cursor = cursor if epoch_index == epoch else 0
        pending = current[start_cursor:]
        loader = DataLoader(pending, batch_size=args.accumulation, num_workers=args.workers,
                            prefetch_factor=1 if args.workers else None, collate_fn=lambda rows: rows)
        for examples in loader:
            next_cursor = cursor + len(examples)
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            losses = []
            for key, action in examples:
                if key != cached_key:
                    supervision = {**rows[key], "images": corpus.images.images_for(key)}
                    cached_sequence = collator(supervision)
                    cached_visual = model.encode_visual(cached_sequence.pixel_values, cached_sequence.image_grid_thw)
                    cached_key = key
                else:
                    supervision = rows[key]
                sequence = cached_sequence
                state, brep = corpus.state_for(key, action)
                loss, metrics = training_action_loss(model, sequence, supervision, action, state, brep,
                                                     visual_features=cached_visual)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite action loss")
                (loss / len(examples)).backward()
                losses.append(float(loss.detach()))
            if world > 1:
                for parameter in model.parameters():
                    if not parameter.requires_grad:
                        continue
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                    parameter.grad.div_(world)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); step += 1
            cursor = next_cursor
            if rank == 0:
                print(json.dumps({"epoch": epoch_index, "global_step": step, "cursor": cursor,
                              "actions": len(examples), "mean_loss": sum(losses) / len(losses),
                              "actions_per_second": len(examples) / (time.perf_counter() - started),
                              "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
                              "record_cache_hits": corpus._record_cache.hits,
                              "record_cache_misses": corpus._record_cache.misses}), flush=True)
            if step % args.checkpoint_every == 0:
                checkpoint(args.output / f"step-{step:08d}.pt", model, optimizer, scheduler,
                           metadata, epoch_index, cursor, step, order_digest(current), rank, world)
            # The next cursor advances only after the optimizer step and checkpoint decision.
        cursor = 0
        checkpoint(args.output / f"epoch-{epoch_index+1:03d}.pt", model, optimizer, scheduler,
                   metadata, epoch_index + 1, 0, step, order_digest(current), rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
