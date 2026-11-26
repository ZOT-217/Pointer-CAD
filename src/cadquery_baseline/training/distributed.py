"""DDP primitives adapted from scripts/pointer_v05_ddp.py, without B+ imports."""

from contextlib import nullcontext
from datetime import timedelta
from importlib import import_module
import os
import random
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class Distributed:
    def __init__(self, device="cuda"):
        # Rich initializes a display ID with Python's RNG on its first lazy import.
        # Complete that non-training initialization before seeding/restoring ranks.
        try:
            import_module("rich.style")
        except ImportError:
            pass
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        if device == "cuda":
            if torch.cuda.device_count() < int(os.environ.get("LOCAL_WORLD_SIZE", 1)):
                raise RuntimeError("one allocated CUDA device per local rank required")
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")  # explicit test harness only
        if self.world > 1:
            dist.init_process_group(
                "nccl" if device == "cuda" else "gloo", timeout=timedelta(minutes=10)
            )

    def gather(self, value):
        result = [None] * self.world
        if self.world > 1:
            dist.all_gather_object(result, value)
        else:
            result[0] = value
        return result

    def sum(self, values):
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(tensor)
        return tensor.tolist()

    def any(self, value):
        return bool(self.sum([int(value)])[0])

    def checked(self, callback):
        value = None
        error = None
        try:
            value = callback()
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = self.gather(error)
        if any(errors):
            raise RuntimeError("\n".join(x for x in errors if x))
        return value

    def on_zero(self, callback):
        return self.checked(lambda: callback() if self.rank == 0 else None)

    def wrap(self, model, unused=False):
        if self.world == 1:
            return model
        return DistributedDataParallel(
            model,
            device_ids=[self.local_rank] if self.device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=unused,
        )

    def no_sync(self, model, last):
        return model.no_sync() if self.world > 1 and not last else nullcontext()

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def balanced_block(groups, seed, step, size):
    """One global source-balanced block; shard by rank, never independent rank streams.

    Uniform source choices; uniform records without replacement within a source in
    this block when possible. Across steps sampling is with replacement. Stateless
    step seed makes resume independent of prefetch and worker scheduling.
    """
    rng = random.Random(f"{seed}:{step}")
    sources = sorted(groups)
    choices = [rng.choice(sources) for _ in range(size)]
    pools = {s: [] for s in sources}
    result = []
    for source in choices:
        if not pools[source]:
            pools[source] = list(groups[source])
            rng.shuffle(pools[source])
        result.append(pools[source].pop())
    return result


def audit_gradients(model, distributed):
    """Smoke-only full gradient equality, including differing unused-parameter sets."""
    grads = torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p))
            .detach()
            .float()
            .flatten()
            for p in model.parameters()
            if p.requires_grad
        ]
    )
    high = grads.clone()
    low = grads.clone()
    if distributed.world > 1:
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
    delta = float((high - low).abs().max())
    norm = float(grads.norm())
    if delta > 1e-6 or not norm > 0:
        raise AssertionError(f"gradient synchronization failed: {delta}, norm {norm}")
    return {"max_rank_gradient_difference": delta, "gradient_norm": norm}
