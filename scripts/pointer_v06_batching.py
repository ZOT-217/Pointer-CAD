"""Bounded Qwen action grouping and the shared v0.6 optimizer-update path."""
from contextlib import nullcontext
from dataclasses import dataclass
import traceback

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class ActionBatchPolicy:
    batch_actions: int = 1
    max_padded_tokens: int = 2304
    max_native_entities: int = 1024

    def __post_init__(self):
        if self.batch_actions not in (1, 2) or min(self.max_padded_tokens, self.max_native_entities) < 1:
            raise ValueError("batch-actions must be 1 or 2 and batch limits must be positive")


def action_size(item):
    """CPU metadata only; no tensor scalar reads or new Native encoding."""
    sequence, _, action, _, brep, _ = item
    boundary = next(a for a in sequence.action_boundaries if a.action_index == action)
    end = sequence.input_ids.numel() if boundary is sequence.action_boundaries[-1] else boundary.end
    tokens = sequence.conditioning_end + end - boundary.start
    entities = len(brep.face_keys) + len(brep.edge_keys) + len(brep.loose_edge_keys)
    return tokens, entities


def group_actions(items, policy):
    """Keep execution/record order; reject an entire adjacent pair if too large."""
    groups, reasons = [], {"tokens": 0, "native": 0}
    for start in range(0, len(items), policy.batch_actions):
        pair = items[start:start + policy.batch_actions]
        if len(pair) == 2:
            sizes = [action_size(item) for item in pair]
            reason = ("tokens" if 2 * max(s[0] for s in sizes) > policy.max_padded_tokens else
                      "native" if sum(s[1] for s in sizes) > policy.max_native_entities else None)
            if reason:
                reasons[reason] += 2
                groups.extend([[item] for item in pair])
                continue
        groups.append(pair)
    return groups, reasons


def rank_check(error, device, world_size, phase):
    """Every rank reaches this check before entering backward or stepping."""
    failed = torch.tensor(int(error is not None), device=device, dtype=torch.int32)
    if world_size > 1:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if bool(failed):
        messages = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(messages, str(error) if error is not None else None)
        else:
            messages[0] = str(error)
        raise RuntimeError(f"{phase} failed on rank(s): {messages}")


def action_optimizer_update(train_module, model, optimizer, scheduler, local_actions, *,
                            prepare, policy, world_size, global_action_count, device):
    """Used by the trainer AND bounded profiling; no unwrapped training forward.

    Preparation retains only CPU Native states and frozen visual features across
    this update. Trainable Native/Qwen activations exist for one group at a time.
    Ranks may choose different fallback groups; padding with idle-anchor forwards
    makes the last reducer-enabled backward occur at the same schedule position.
    """
    if global_action_count < 1:
        raise ValueError("cannot optimize an empty action block")
    optimizer.zero_grad(set_to_none=True)
    error = None
    try:
        items = [prepare(action) for action in local_actions]
        groups, reasons = group_actions(items, policy)
    except Exception as exc:
        error = traceback.format_exc()
    rank_check(error, device, world_size, "action preparation")
    steps = torch.tensor(len(groups), device=device, dtype=torch.int64)
    if world_size > 1:
        dist.all_reduce(steps, op=dist.ReduceOp.MAX)
    steps = int(steps)
    detached = []
    for index in range(steps):
        group = groups[index] if index < len(groups) else []
        context = train_module.no_sync() if world_size > 1 and index + 1 < steps else nullcontext()
        with context:
            error = None
            try:
                if len(group) == 2:
                    output = train_module(actions=group)
                elif group:
                    output = train_module(*group[0])
                else:
                    # CUDA DDP indexes the relocated args/kwargs even for an
                    # idle rank. An explicit None keeps that container nonempty
                    # while retaining the zero-loss anchor and reducer schedule.
                    output = train_module(action=None)
                if not bool(torch.isfinite(output).all()):
                    error = "nonfinite action loss"
            except Exception as exc:
                error = traceback.format_exc()
            rank_check(error, device, world_size, "action forward")
            # DDP averages rank gradients; this is the global action mean even
            # for partial blocks, fallback groups and idle ranks.
            (output.sum() * (world_size / global_action_count)).backward()
        if group:
            detached.extend(output.detach().reshape(-1).unbind())
        del output
    # Do not let one rank step after another rank rejects a gradient. Checking
    # the returned norm permits a collective error before any optimizer update.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
    rank_check(None if bool(torch.isfinite(norm)) else "nonfinite gradient norm",
               device, world_size, "gradient clipping")
    optimizer.step()
    scheduler.step()
    losses = torch.stack(detached).cpu().tolist() if detached else []
    return dict(loss_sum=sum(losses), losses=losses, local_actions=len(items),
                batched_actions=sum(len(g) for g in groups if len(g) == 2),
                fallback_actions=sum(reasons.values()), fallback_reasons=reasons,
                singleton_actions=sum(len(g) for g in groups if len(g) == 1),
                local_forwards=len(groups), schedule_forwards=steps, idle_forwards=steps-len(groups),
                gradient_norm=float(norm))
