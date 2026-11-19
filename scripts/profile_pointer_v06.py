#!/usr/bin/env python3
"""Bounded real-record single-device benchmark. Never evaluates or saves training checkpoints."""

from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from transformers import AutoProcessor
from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    training_action_losses_v06,
    action_inputs_v05,
)
from scripts.train_pointer_v06_ddp import build_v06_model
from scripts.pointer_v05_scaleup_common import MODEL


class Timings:
    """Inclusive host elapsed/process time and stream event spans; no phase synchronization."""

    def __init__(self):
        self.rows = []

    @contextmanager
    def phase(self, name):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            with torch.profiler.record_function(name):
                yield
        finally:
            end.record()
            self.rows.append(
                (
                    name,
                    time.perf_counter() - wall,
                    time.process_time() - cpu,
                    start,
                    end,
                )
            )

    def summary(self):
        result = defaultdict(
            lambda: dict(
                calls=0, host_elapsed_s=0.0, process_cpu_s=0.0, stream_span_s=0.0
            )
        )
        for name, wall, cpu, start, end in self.rows:
            row = result[name]
            row["calls"] += 1
            row["host_elapsed_s"] += wall
            row["process_cpu_s"] += cpu
            row["stream_span_s"] += start.elapsed_time(end) / 1000
        return dict(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workload", type=Path)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--defer-reads", action="store_true")
    p.add_argument("--describe", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--legacy-banks", action="store_true")
    p.add_argument("--batch-actions", type=int, choices=(1, 2, 4), default=1)
    p.add_argument(
        "--disable-dropout",
        action="store_true",
        help="validation only: compare gradients without batch-dependent dropout RNG",
    )
    p.add_argument(
        "--check",
        type=Path,
        help="write losses and all active gradients for one update",
    )
    args = p.parse_args()
    if not 1 <= args.iterations <= 10 or not 0 <= args.warmup <= 4:
        p.error("bounded to 1..10 measured and 0..4 warmup updates")
    excluded = int(args.check is not None) + int(args.profile)
    if args.check and args.profile and args.iterations == 1:
        excluded = 1
    if not args.describe and args.iterations <= excluded:
        p.error("need at least one timed update in addition to check/profile updates")
    args.output.mkdir(parents=True, exist_ok=False)

    # Include startup and exception tracebacks in each invocation's own AFS directory.
    class Tee:
        def __init__(self, stream, log):
            self.stream, self.log = stream, log

        def write(self, s):
            self.stream.write(s)
            self.log.write(s)
            self.log.flush()

        def flush(self):
            self.stream.flush()
            self.log.flush()

    log = (args.output / "console.log").open("w", buffering=1)
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print(vars(args), flush=True)
    random.seed(20261016)
    np.random.seed(20261016)
    torch.manual_seed(20261016)
    selection = load_v06_selection(args.selection)
    if args.workload:
        workload = json.loads(args.workload.read_text())
        wanted = {tuple(a["identity"]) for a in workload}
        selection["records"] = [
            r for r in selection["records"] if tuple(r["identity"]) in wanted
        ]
    else:
        selection["records"] = selection["records"][:4]
    started = time.perf_counter()
    corpus = CertifiedPointerV06Corpus(selection, split="train")
    grammar = {
        token: i
        for i, token in enumerate(
            next(iter(corpus.records.values())).supervision["grammar_vocabulary"]
        )
    }
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    if args.describe:
        result = []
        for key, record in corpus.records.items():
            seq = corpus.collate_record(key, collator)
            for a in seq.action_boundaries:
                state, brep = corpus.state_for(key, a.action_index)
                ids, _, _ = action_inputs_v05(seq, a.action_index)
                result.append(
                    dict(
                        identity=key,
                        action=a.action_index,
                        tokens=ids.numel(),
                        prefix=seq.conditioning_end,
                        pointers=sum(
                            t.action_index == a.action_index
                            for t in seq.pointer_positions
                        ),
                        faces=len(brep.face_keys),
                        edges=len(brep.edge_keys),
                        loose_edges=len(brep.loose_edge_keys),
                    )
                )
        (args.output / "actions.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        corpus.close()
        return
    if not args.workload:
        p.error(
            "--workload required for measurement; use --describe to choose fixed actions"
        )
    if len(workload) != 4:
        p.error("workload must contain exactly four actions")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = build_v06_model(grammar, device)
    model.reuse_action_banks = not args.legacy_banks
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=44548)
    timer = Timings()
    # Instance-local wrappers: production code has no timing overhead or extra sync.
    for name in (
        "encode_visual",
        "_native_maps",
        "_prepare_embeddings",
        "_backbone_forward",
        "candidate_view",
        "feedback_for",
        "loss",
    ):
        original = getattr(model, name)

        def wrapped(*a, _fn=original, _name=name, **kw):
            with timer.phase(_name):
                return _fn(*a, **kw)

        setattr(model, name, wrapped)
    hooks = []
    for name, module in [
        ("grammar_head", model.grammar_head),
        ("numeric_heads", model.numeric_heads),
        ("pointer_heads", model.query_heads),
    ]:
        stack = []

        def before(module, inputs, _name=name, _stack=stack):
            ctx = timer.phase(_name)
            ctx.__enter__()
            _stack.append(ctx)

        def after(module, inputs, output, _stack=stack):
            _stack.pop().__exit__(None, None, None)

        hooks.extend(
            [
                module.register_forward_pre_hook(before),
                module.register_forward_hook(after),
            ]
        )
    cached_key = sequence = visual = None
    updates = []
    print("startup_seconds", time.perf_counter() - started, flush=True)
    for iteration in range(args.warmup + args.iterations):
        profiler = None
        if args.profile and iteration == args.warmup + args.iterations - 1:
            profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            profiler.__enter__()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if args.disable_dropout:
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timer.rows.clear()
        started = time.perf_counter()
        cpu_started = time.process_time()
        losses = []
        action_rows = []
        pending = []
        for item in workload:
            key, action = tuple(item["identity"]), item["action"]
            action_started = time.perf_counter()
            if key != cached_key:
                with timer.phase("collate_record"):
                    sequence = corpus.collate_record(key, collator)
                visual = model.encode_visual(
                    sequence.pixel_values, sequence.image_grid_thw
                )
                cached_key = key
            with timer.phase("state_for"):
                state, brep = corpus.state_for(key, action)
            pending.append(
                (sequence, corpus.records[key].supervision, action, state, brep, visual)
            )
            if len(pending) < args.batch_actions:
                action_rows.append(
                    dict(
                        identity=key,
                        action=action,
                        host_elapsed_s=time.perf_counter() - action_started,
                    )
                )
                continue
            with timer.phase("action_loss"):
                if args.batch_actions == 1:
                    loss, _ = training_action_loss_v06(
                        model,
                        sequence,
                        corpus.records[key].supervision,
                        action,
                        state,
                        brep,
                        visual_features=visual,
                        collect_metrics=False,
                    )
                    group_losses = [loss]
                else:
                    group_losses = training_action_losses_v06(model, pending)
                    loss = torch.stack(group_losses).sum()
            if not args.defer_reads and not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite action loss")
            with timer.phase("backward"):
                (loss / len(workload)).backward()
            losses.extend(
                v.detach() if args.defer_reads else float(v.detach())
                for v in group_losses
            )
            action_rows.append(
                dict(
                    identity=key,
                    action=action,
                    host_elapsed_s=time.perf_counter() - action_started,
                )
            )
            pending.clear()
            del loss, state, brep, group_losses
        with timer.phase("boundary_reads"):
            values = torch.stack(losses).cpu().tolist() if args.defer_reads else losses
            if not all(np.isfinite(values)):
                raise FloatingPointError("nonfinite action loss")
        with timer.phase("clip"):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
        if args.check and iteration == args.warmup:
            torch.save(
                {
                    "losses": values,
                    "grads": {
                        n: p.grad.detach().cpu()
                        for n, p in model.named_parameters()
                        if p.grad is not None
                    },
                    "buffers": {
                        n: b.detach().cpu()
                        for n, b in model.named_buffers()
                        if not n.startswith("base_model.")
                    },
                },
                args.check,
            )
        with timer.phase("optimizer"):
            optimizer.step()
            scheduler.step()
        wait_started = time.perf_counter()
        torch.cuda.synchronize()
        wait = time.perf_counter() - wait_started
        row = dict(
            iteration=iteration,
            warmup=iteration < args.warmup,
            seconds=time.perf_counter() - started,
            process_cpu_s=time.process_time() - cpu_started,
            loss=values,
            actions=action_rows,
            completion_wait_s=wait,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            phases=timer.summary(),
        )
        print(json.dumps(row), flush=True)
        if profiler:
            profiler.__exit__(None, None, None)
            (args.output / "kernels.txt").write_text(
                profiler.key_averages().table(
                    sort_by="self_cuda_time_total", row_limit=35
                )
            )
            (args.output / "cpu.txt").write_text(
                profiler.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=35
                )
            )
            profiler.export_chrome_trace(str(args.output / "trace.json"))
        # Gradient serialization and profiler runs are correctness/diagnostic
        # updates, excluded from throughput comparisons.
        if (
            iteration >= args.warmup
            and not profiler
            and not (args.check and iteration == args.warmup)
        ):
            updates.append(row)
    prop = torch.cuda.get_device_properties(device)
    result = dict(
        device=prop.name,
        total_memory=prop.total_memory,
        sm_count=prop.multi_processor_count,
        torch=torch.__version__,
        ddp=False,
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        workload=workload,
        updates=updates,
        actions_per_second=4 * len(updates) / sum(r["seconds"] for r in updates),
        peak_allocated=max(r["peak_allocated"] for r in updates),
        peak_reserved=max(r["peak_reserved"] for r in updates),
        timing_note="Nested phases are inclusive. Stream spans include stream idle/CPU launch gaps, not kernel busy time. Process CPU is all host threads; completion wait is explicit device wait. Action host times are asynchronous in defer mode.",
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2))
    print("actions_per_second", result["actions_per_second"], flush=True)
    corpus.close()


if __name__ == "__main__":
    main()
