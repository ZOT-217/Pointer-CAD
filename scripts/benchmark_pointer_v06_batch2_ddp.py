#!/usr/bin/env python3
"""Bounded real-certified benchmark/smoke of the exact v0.6 DDP update path.

No evaluation, trainer resume, training checkpoints or data writes. At most 31
specified actions, two warmup passes and four measured passes. torchrun is
supported for a later manual GPU smoke; single-device mode uses the same wrapper.
"""

import argparse
from datetime import timedelta
from functools import partial
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoProcessor

from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    training_action_losses_v06,
)
from scripts.pointer_v05_ddp import (
    ActionLossModule,
    RankConfig,
    action_blocks,
    configure_cuda,
    rank_zero_call,
)
from pcad_extended.training.batching import (
    ActionBatchPolicy,
    action_optimizer_update,
    action_size,
)
from scripts.train_pointer_v06_ddp import build_v06_model
from scripts.pointer_v05_scaleup_common import MODEL
from scripts.train_pointer_v05_vlm import trainable_digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-actions", type=int, choices=(1, 2), default=1)
    p.add_argument("--batch-max-padded-tokens", type=int, default=2304)
    p.add_argument("--batch-max-native-entities", type=int, default=1024)
    p.add_argument("--global-actions-per-update", type=int, default=4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument(
        "--disable-dropout", action="store_true", help="gradient validation only"
    )
    p.add_argument(
        "--check",
        type=Path,
        help="first measured update losses, clipped gradients and BN buffers",
    )
    p.add_argument(
        "--four-gpu-smoke",
        action="store_true",
        help="require four NCCL ranks, full+partial blocks, mixed heads, and a final forced-fallback pass",
    )
    args = p.parse_args()
    if (
        not 0 <= args.warmup <= 2
        or not 1 <= args.iterations <= 4
        or (args.check and args.iterations < 2)
    ):
        p.error(
            "bounded to 0..2 warmup / 1..4 measured passes, at least 2 with --check"
        )
    policy = ActionBatchPolicy(
        args.batch_actions, args.batch_max_padded_tokens, args.batch_max_native_entities
    )
    rank = RankConfig.from_env()
    if args.four_gpu_smoke and (
        rank.world_size != 4
        or args.global_actions_per_update != 16
        or args.batch_actions != 2
        or args.iterations != 2
        or args.warmup != 1
    ):
        p.error(
            "four-GPU smoke requires world=4, global=16, Batch2, warmup=1, iterations=2"
        )
    device = configure_cuda(rank)
    if rank.world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    corpus = None
    try:
        rank_zero_call(rank, lambda: args.output.mkdir(parents=True, exist_ok=False))
        log = (args.output / f"rank-{rank.rank}-console.log").open("w", buffering=1)

        class Tee:
            def __init__(self, stream):
                self.stream = stream

            def write(self, s):
                self.stream.write(s)
                log.write(s)
                log.flush()

            def flush(self):
                self.stream.flush()
                log.flush()

        sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
        print(vars(args), flush=True)
        workload = json.loads(args.workload.read_text())
        if not 1 <= len(workload) <= (31 if args.four_gpu_smoke else 12):
            raise ValueError("workload exceeds the bounded certified Action limit")
        order = [(tuple(a["identity"]), a["action"]) for a in workload]
        if len(set(order)) != len(order):
            raise ValueError("smoke workload duplicates supervised Actions")
        blocks = list(
            action_blocks(order, args.global_actions_per_update, rank.world_size)
        )
        if args.four_gpu_smoke and (
            len(blocks) != 2
            or len(blocks[0][0]) != 16
            or not 1 <= len(blocks[1][0]) < 16
        ):
            raise ValueError(
                "four-GPU smoke requires one full and one uneven global Action block"
            )
        selection = load_v06_selection(args.selection)
        wanted = {key for key, _ in order}
        selection["records"] = [
            r for r in selection["records"] if tuple(r["identity"]) in wanted
        ]
        random.seed(20261016)
        np.random.seed(20261016)
        torch.manual_seed(20261016)
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        head_signatures = []
        for local_rank in range(rank.world_size):
            kinds = set()
            for _, per_rank, _ in blocks:
                for key, action in per_rank[local_rank]:
                    kinds.update(
                        t["kind"]
                        for t in corpus.records[key].supervision["pointer_targets"]
                        if t["action_index"] == action
                    )
            head_signatures.append(sorted(kinds))
        if args.four_gpu_smoke and (
            len({tuple(k) for k in head_signatures}) < 2
            or not any("EDGE" in k for k in head_signatures)
            or not any("EDGE" not in k for k in head_signatures)
        ):
            raise ValueError(
                "smoke must exercise different Pointer/Owner heads across ranks"
            )
        grammar = {
            t: i
            for i, t in enumerate(
                next(iter(corpus.records.values())).supervision["grammar_vocabulary"]
            )
        }
        processor = AutoProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False
        )
        collator = Stage2QwenCollator(
            processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
        )
        model = build_v06_model(grammar, device)
        wrapper = ActionLossModule(
            model,
            partial(training_action_loss_v06, collect_metrics=False),
            batch_loss_fn=training_action_losses_v06,
        )
        module = (
            DistributedDataParallel(
                wrapper,
                device_ids=[rank.local_rank],
                find_unused_parameters=True,
                broadcast_buffers=False,
            )
            if rank.world_size > 1
            else wrapper
        )
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=62502 if args.four_gpu_smoke else 44548
        )
        cached_key = sequence = visual = None
        sizes = {}

        def prepare(item):
            nonlocal cached_key, sequence, visual
            key, action = item
            if cached_key != key:
                sequence = corpus.collate_record(key, collator)
                visual = model.encode_visual(
                    sequence.pixel_values, sequence.image_grid_thw
                )
                cached_key = key
            state, brep = corpus.state_for(key, action)
            result = (
                sequence,
                corpus.records[key].supervision,
                action,
                state,
                brep,
                visual,
            )
            sizes["/".join(key) + f"/action-{action}"] = action_size(result)
            return result

        updates, saved_check, optimizer_steps = [], False, 0
        snapshot = {}

        def before_step(opt, positional, keywords):
            if args.check and capture:
                snapshot.update(
                    grads={
                        n: p.grad.detach().cpu().clone()
                        for n, p in model.named_parameters()
                        if p.grad is not None
                    },
                    buffers={
                        n: b.detach().cpu().clone()
                        for n, b in model.named_buffers()
                        if not n.startswith("base_model.")
                    },
                )

        hook = optimizer.register_step_pre_hook(before_step)
        for iteration in range(args.warmup + args.iterations):
            forced_fallback = (
                args.four_gpu_smoke and iteration == args.warmup + args.iterations - 1
            )
            update_policy = ActionBatchPolicy(2, 1, 1) if forced_fallback else policy
            for block, per_rank, cursor in blocks:
                model.train()
                if args.disable_dropout:
                    for layer in model.modules():
                        if isinstance(layer, torch.nn.Dropout):
                            layer.eval()
                capture = bool(
                    args.check and iteration == args.warmup and not saved_check
                )
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                started, cpu = time.perf_counter(), time.process_time()
                row = action_optimizer_update(
                    module,
                    model,
                    optimizer,
                    scheduler,
                    per_rank[rank.rank],
                    prepare=prepare,
                    policy=update_policy,
                    world_size=rank.world_size,
                    global_action_count=len(block),
                    device=device,
                )
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                process_cpu = time.process_time() - cpu
                if rank.world_size > 1:
                    slowest = torch.tensor(elapsed, device=device, dtype=torch.float64)
                    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                    elapsed = float(slowest)
                row.update(
                    iteration=iteration,
                    cursor=cursor,
                    global_actions=len(block),
                    seconds=elapsed,
                    forced_fallback=forced_fallback,
                    process_cpu_s=process_cpu,
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device),
                    warmup=iteration < args.warmup,
                    check_excluded=capture,
                )
                owner_grad = model.edge_owner_context.projection.weight.grad
                row["owner_gradient_nonzero"] = owner_grad is not None and bool(
                    torch.count_nonzero(owner_grad)
                )
                optimizer_steps += 1
                if capture:
                    snapshot["losses"] = row["losses"]
                    path = (
                        args.check
                        if rank.world_size == 1
                        else Path(str(args.check) + f".rank-{rank.rank}")
                    )
                    torch.save(snapshot, path)
                    snapshot.clear()
                    saved_check = True
                print(json.dumps(row), flush=True)
                if not row["warmup"] and not capture:
                    updates.append(row)
        hook.remove()
        # Outside timed updates: check matching update counts and parameters on
        # real DDP replicas. Native BN buffers intentionally remain rank-local.
        check = dict(
            optimizer_steps=optimizer_steps,
            scheduler_steps=scheduler.last_epoch,
            trainable_sha256=trainable_digest(model),
            active_gradient_keys=[
                n for n, p in model.named_parameters() if p.grad is not None
            ],
        )
        replicas = [None] * rank.world_size
        if rank.world_size > 1:
            dist.all_gather_object(replicas, check)
        else:
            replicas[0] = check
        if any(r != replicas[0] for r in replicas):
            raise RuntimeError("DDP replicas/update counts diverged")
        prop = torch.cuda.get_device_properties(device)
        gate = dict(
            normal_batched=sum(
                r["batched_actions"] for r in updates if not r["forced_fallback"]
            ),
            forced_fallback=sum(
                r["fallback_actions"] for r in updates if r["forced_fallback"]
            ),
            owner_gradient_nonzero=any(
                r["owner_gradient_nonzero"] for r in updates if not r["forced_fallback"]
            ),
            finite_gradients=all(np.isfinite(r["gradient_norm"]) for r in updates),
            memory_ok=max(r["peak_reserved"] for r in updates)
            < 0.95 * prop.total_memory,
        )
        gates = [None] * rank.world_size
        if rank.world_size > 1:
            dist.all_gather_object(gates, gate)
        else:
            gates[0] = gate
        if args.four_gpu_smoke and (
            not all(g["finite_gradients"] and g["memory_ok"] for g in gates)
            or not any(g["owner_gradient_nonzero"] for g in gates)
            or sum(g["normal_batched"] for g in gates) == 0
            or sum(g["forced_fallback"] for g in gates) == 0
        ):
            raise RuntimeError(
                f"four-GPU smoke failed gradient/Batch2/fallback/HBM gate: {gates}"
            )
        result = dict(
            args={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            world_size=rank.world_size,
            rank=rank.rank,
            device=prop.name,
            total_memory=prop.total_memory,
            sm_count=prop.multi_processor_count,
            ddp=rank.world_size > 1,
            wrapper_forward=True,
            workload_sizes=sizes,
            updates=updates,
            replica_checks=replicas,
            smoke_passed=args.four_gpu_smoke,
            smoke_gates=gates,
            pointer_heads_by_rank=head_signatures,
            normal_actions_per_second=(
                sum(r["global_actions"] for r in updates if not r["forced_fallback"])
                / sum(r["seconds"] for r in updates if not r["forced_fallback"])
            ),
            actions_per_second=sum(r["global_actions"] for r in updates)
            / sum(r["seconds"] for r in updates),
            peak_allocated=max(r["peak_allocated"] for r in updates),
            peak_reserved=max(r["peak_reserved"] for r in updates),
        )
        (args.output / f"rank-{rank.rank}-results.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print("actions_per_second", result["actions_per_second"], flush=True)
    finally:
        if corpus is not None:
            corpus.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
