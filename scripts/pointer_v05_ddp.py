"""Small distributed primitives for the B4 action-level trainer."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import random
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from pcad_extended.training.timing import timed_forward

from models.crs_pointercad import training_action_loss
from models.crs_pointercad.action_order import order_digest
from scripts import train_provisional_v2_vlm as legacy


@dataclass(frozen=True)
class RankConfig:
    rank: int
    local_rank: int
    world_size: int
    local_world_size: int

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        rank = int(env.get("RANK", "0"))
        local_rank = int(env.get("LOCAL_RANK", "0"))
        world = int(env.get("WORLD_SIZE", "1"))
        local_world = int(env.get("LOCAL_WORLD_SIZE", "1"))
        if (
            world < 1
            or local_world < 1
            or local_world > world
            or not 0 <= rank < world
            or not 0 <= local_rank < local_world
        ):
            raise ValueError(
                "invalid torchrun rank/local-rank/world-size configuration"
            )
        if world > 1 and any(
            name not in env
            for name in (
                "RANK",
                "LOCAL_RANK",
                "LOCAL_WORLD_SIZE",
                "MASTER_ADDR",
                "MASTER_PORT",
            )
        ):
            raise ValueError(
                "distributed training requires the standard torchrun environment"
            )
        return cls(rank, local_rank, world, local_world)


def configure_cuda(rank, cuda=torch.cuda):
    if not cuda.is_available() or cuda.device_count() < rank.local_world_size:
        raise RuntimeError(
            "one visible CUDA device per local torchrun process is required"
        )
    cuda.set_device(rank.local_rank)
    return torch.device("cuda", rank.local_rank)


def action_blocks(order, global_actions, world_size, start_cursor=0):
    """Yield full or final partial global blocks without duplicating actions."""
    if (
        global_actions < world_size
        or global_actions % world_size
        or start_cursor < 0
        or start_cursor > len(order)
    ):
        raise ValueError(
            "global actions must be a multiple of world size; cursor must be in the epoch"
        )
    if start_cursor != len(order) and start_cursor % global_actions:
        raise ValueError("resume cursor is not at a global optimizer boundary")
    for cursor in range(start_cursor, len(order), global_actions):
        block = order[cursor : cursor + global_actions]
        per_rank = [[] for _ in range(world_size)]
        offset = (cursor // global_actions) % world_size
        for index, action in enumerate(block):
            per_rank[(offset + index) % world_size].append(action)
        yield block, per_rank, cursor + len(block)


class ActionLossModule(nn.Module):
    """Put the complete trainable action graph inside DDP.forward."""

    def __init__(
        self,
        model,
        loss_fn=None,
        dummy_anchor="grammar_head.weight",
        batch_loss_fn=None,
    ):
        super().__init__()
        self.model = model
        self.loss_fn = training_action_loss if loss_fn is None else loss_fn
        self.batch_loss_fn = batch_loss_fn
        if (
            dummy_anchor not in dict(model.named_parameters())
            or not dict(model.named_parameters())[dummy_anchor].requires_grad
        ):
            raise ValueError(
                "idle-rank anchor must be an always-active trainable parameter"
            )
        self.dummy_anchor = dummy_anchor

    @timed_forward("loss_module_inside_ddp")
    def forward(
        self,
        sequence=None,
        supervision=None,
        action=None,
        state=None,
        brep=None,
        visual_features=None,
        *,
        actions=None,
    ):
        if actions is not None:
            if self.batch_loss_fn is None or len(actions) != 2:
                raise ValueError(
                    "action batching requires a configured two-action loss"
                )
            # Return both losses through DDP. The caller sums them and applies
            # global ACTION-count normalization, never microbatch averaging.
            return torch.stack(self.batch_loss_fn(self.model, actions))
        if action is None:
            # A final partial block may leave a rank idle. Participate in the
            # same reducer schedule without processing a duplicate CAD action.
            anchor = dict(self.model.named_parameters())[self.dummy_anchor]
            return anchor.reshape(-1)[0].float() * 0.0
        loss, _ = self.loss_fn(
            self.model,
            sequence,
            supervision,
            action,
            state,
            brep,
            visual_features=visual_features,
        )
        return loss


def global_loss_factor(world_size, actions_in_block):
    if actions_in_block < 1:
        raise ValueError("cannot optimize an empty action block")
    return world_size / actions_in_block


def local_checkpoint_state(model):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "buffers": {
            name: value.detach().cpu().clone()
            for name, value in model.named_buffers()
            if not name.startswith("base_model.")
        },
    }


def _exact(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_exact(left[key], right[key]) for key in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(_exact(a, b) for a, b in zip(left, right))
        )
    return left == right


def publish_checkpoint(
    path, model, optimizer, scheduler, metadata, epoch, cursor, step, order, rank
):
    local = local_checkpoint_state(model)
    states = [None] * rank.world_size
    if rank.world_size > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    error = None
    if rank.rank == 0:
        try:
            legacy.save_checkpoint(
                Path(path),
                model,
                optimizer,
                scheduler,
                metadata,
                epoch,
                cursor,
                step,
                order_digest(order),
                order_digest(order[:cursor]),
                states,
            )
        except Exception as exc:
            error = f"checkpoint publication failed: {exc}"
    if rank.world_size > 1:
        message = [error]
        dist.broadcast_object_list(message, src=0)
        error = message[0]
        dist.barrier()
    if error:
        raise RuntimeError(error)


def restore_checkpoint(
    saved, model, optimizer, scheduler, metadata, expected_order, rank
):
    previous = saved.get("metadata", {})
    for name, actual in (
        ("world_size", rank.world_size),
        ("local_world_size", rank.local_world_size),
        ("global_actions_per_update", metadata["global_actions_per_update"]),
    ):
        if previous.get(name) != actual:
            raise ValueError(
                f"cannot resume {name}={previous.get(name)} with {actual}; use a separate experiment"
            )
    if saved.get("format") != metadata["checkpoint_format"] or previous != metadata:
        raise ValueError("DDP checkpoint experiment/model/data identity differs")
    if saved.get("order_hash") != order_digest(expected_order):
        raise ValueError("DDP checkpoint action order differs")
    cursor, step = int(saved["cursor"]), int(saved["global_step"])
    batch = metadata["global_actions_per_update"]
    if not 0 <= cursor <= len(expected_order) or (
        cursor != len(expected_order) and cursor % batch
    ):
        raise ValueError("DDP checkpoint cursor is not an optimizer boundary")
    if saved.get("consumed_hash") != order_digest(expected_order[:cursor]):
        raise ValueError("DDP checkpoint consumed-action identity differs")
    expected_state = {
        name: value
        for name, value in model.state_dict().items()
        if name in metadata["trainable_shapes"] or not name.startswith("base_model.")
    }
    if set(saved["model"]) != set(expected_state) or any(
        saved["model"][name].shape != value.shape
        or saved["model"][name].dtype != value.dtype
        for name, value in expected_state.items()
    ):
        raise ValueError("DDP checkpoint model tensor contract differs")
    incompatible = model.load_state_dict(saved["model"], strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(
        incompatible.missing_keys
    ):
        raise ValueError("DDP checkpoint trainable keys differ")
    states = saved["rng_by_rank"]
    if len(states) != rank.world_size:
        raise ValueError("DDP checkpoint has incomplete per-rank state")
    local = states[rank.rank]
    buffers = {
        name: value
        for name, value in model.named_buffers()
        if not name.startswith("base_model.")
    }
    if set(local["buffers"]) != set(buffers):
        raise ValueError("DDP checkpoint rank-local BN buffers differ")
    with torch.no_grad():
        for name, value in buffers.items():
            restored = local["buffers"][name]
            if value.shape != restored.shape or value.dtype != restored.dtype:
                raise ValueError("DDP checkpoint BN buffer shape/dtype differs")
            value.copy_(restored.to(value.device))
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    if not _exact(optimizer.state_dict(), saved["optimizer"]) or not _exact(
        scheduler.state_dict(), saved["scheduler"]
    ):
        raise ValueError("DDP optimizer/scheduler restoration is not exact")
    random.setstate(local["python"])
    np.random.set_state(local["numpy"])
    torch.set_rng_state(local["cpu"])
    if local["cuda"] is not None:
        torch.cuda.set_rng_state(local["cuda"])
    # state_dict includes every alias of a shared module; named_buffers above
    # deduplicates them. All aliases refer to the restored rank-local buffers,
    # so none may be compared against rank 0's model snapshot.
    buffer_names = dict(model.named_buffers(remove_duplicate=False))
    if any(
        not torch.equal(model.state_dict()[name].cpu(), value)
        for name, value in saved["model"].items()
        if name not in buffer_names
    ):
        raise ValueError("DDP model restoration is not exact")
    if any(
        not torch.equal(value.cpu(), local["buffers"][name])
        for name, value in buffers.items()
    ):
        raise ValueError("DDP rank-local buffer restoration is not exact")
    if not _exact(local_checkpoint_state(model), local):
        raise ValueError("DDP rank-local RNG restoration is not exact")
    return int(saved["epoch"]), cursor, step


def rank_zero_call(rank, callback):
    """Run checkpoint-independent work on rank zero while other ranks wait."""
    if rank.world_size > 1:
        dist.barrier()
    result, error = None, None
    if rank.rank == 0:
        try:
            result = callback()
        except Exception:
            error = "rank-zero operation failed:\n" + traceback.format_exc()
    if rank.world_size > 1:
        message = [error]
        dist.broadcast_object_list(message, src=0)
        error = message[0]
        dist.barrier()
    if error:
        raise RuntimeError(error)
    return result
