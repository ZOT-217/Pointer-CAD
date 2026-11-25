"""Bounded Qwen action grouping and the shared v0.6 optimizer-update path."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import traceback

import torch
from pcad_extended.training.timing import span
import torch.distributed as dist


@dataclass(frozen=True)
class ActionBatchPolicy:
    batch_actions: int = 1
    max_padded_tokens: int = 2304
    max_native_entities: int = 1024

    def __post_init__(self):
        if (
            self.batch_actions not in (1, 2)
            or min(self.max_padded_tokens, self.max_native_entities) < 1
        ):
            raise ValueError(
                "batch-actions must be 1 or 2 and batch limits must be positive"
            )


# One explicit exception. Keep the original sampler slot and zero its loss;
# do not remove any Action from the order or change the global denominator.
SINGLETON_EXCEPTION = {
    "identity": ["zero2cad100k-train", "sample-54578", "000", "v000"],
    "action_index": 8,
    "command_sha256": "c6bb70000d4b096ad36a8ac0ac6e983d5290f41015c47e6627451a88ecee8e76",
    "input_tokens": 329808,
    "policy": "zero_loss_keep_sampler_slot_v1",
}


def singleton_exception_matches(action_item):
    key, action = action_item
    return tuple(key) == tuple(SINGLETON_EXCEPTION["identity"]) and action == 8


def load_excluded_actions(path, records):
    """Validate explicit frozen units; never infer exclusions from input size."""
    policy = json.loads(Path(path).read_text())
    if (
        set(policy) != {"policy", "actions"}
        or policy["policy"] != "zero_loss_keep_sampler_slot_v1"
    ):
        raise ValueError("unsupported excluded Actions policy")
    lookup = {}
    for entry in policy["actions"]:
        if set(entry) != {"identity", "action_index", "command_sha256", "input_tokens"}:
            raise ValueError("malformed excluded Action")
        key, action = tuple(entry["identity"]), entry["action_index"]
        if (
            len(key) != 4
            or not all(isinstance(s, str) for s in key)
            or type(action) is not int
            or type(entry["input_tokens"]) is not int
            or entry["input_tokens"] < 1
            or (key, action) in lookup
        ):
            raise ValueError("duplicate or malformed excluded Action identity")
        if key not in records:
            raise ValueError(
                "excluded Action record absent from frozen training selection"
            )
        supervision = records[key].supervision
        if supervision["command_sha256"] != entry["command_sha256"] or action not in {
            b["action_index"] for b in supervision["command"]["action_boundaries"]
        }:
            raise ValueError(
                "excluded Action differs from frozen command/Action identity"
            )
        lookup[key, action] = entry
    return policy, lookup


def log_excluded_action(entry, *, rank, epoch, step, limit, reason):
    event = dict(
        entry,
        event="explicit_training_unit_exception",
        rank=rank,
        epoch=epoch,
        step=step,
        limit=limit,
        reason=reason,
        policy="zero_loss_keep_sampler_slot_v1",
    )
    print(json.dumps(event), flush=True)
    return event


def excluded_action_entry(
    action_item, exclusions, *, rank, step, epoch=None, limit=None
):
    key, action = action_item
    entry = exclusions.get((tuple(key), action))
    if entry is not None:
        return log_excluded_action(
            entry,
            rank=rank,
            epoch=epoch,
            step=step,
            limit=limit,
            reason="historical_explicit_exception",
        )
    return None


def action_input_tokens(sequence, action):
    boundary = next(a for a in sequence.action_boundaries if a.action_index == action)
    end = (
        sequence.input_ids.numel()
        if boundary is sequence.action_boundaries[-1]
        else boundary.end
    )
    return sequence.conditioning_end + end - boundary.start


class OversizedActionInput(ValueError):
    """Only the prepared singleton input-length condition; never a GPU OOM."""

    def __init__(self, identity, action, tokens, limit):
        self.entry = dict(
            identity=list(identity), action_index=action, input_tokens=tokens
        )
        super().__init__(
            f"singleton input exceeds explicit limit before forward: "
            f"identity={identity}, action_index={action}, input_tokens={tokens}, limit={limit}"
        )


def check_singleton_length(sequence, action, identity, limit):
    tokens = action_input_tokens(sequence, action)
    if limit is not None and tokens > limit:
        raise OversizedActionInput(identity, action, tokens, limit)
    return tokens


def oversized_action_entry(sequence, action_item, limit, *, rank, epoch, step):
    key, action = action_item
    try:
        check_singleton_length(sequence, action, key, limit)
    except OversizedActionInput as exc:
        return log_excluded_action(
            exc.entry,
            rank=rank,
            epoch=epoch,
            step=step,
            limit=limit,
            reason="prepared_input_exceeds_limit",
        )
    return None


class ExclusionStatistics:
    """Committed occurrences and distinct identities, starting at policy adoption.

    Metrics are already checkpoint-adjacent durable state. Restore only completed
    updates at/before the checkpoint, choosing the last row for replayed steps.
    No sampler replay or new checkpoint tensor/state format is needed.
    """

    def __init__(self, start_step):
        self.start_step = start_step
        self.occurrences = self.automatic = self.historical = 0
        self.identities = set()

    @classmethod
    def from_metrics(cls, path, resume_step):
        rows = {}
        if Path(path).exists():
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                if (
                    row.get("phase") == "optimizer"
                    and row["global_step"] <= resume_step
                    and "exclusion_statistics_start_step" in row
                ):
                    rows[row["global_step"]] = row
        result = cls(
            min(
                (r["exclusion_statistics_start_step"] for r in rows.values()),
                default=resume_step,
            )
        )
        for step in sorted(rows):
            result.commit(rows[step].get("excluded_action_events", []))
        return result

    def commit(self, events):
        for event in events:
            self.occurrences += 1
            self.automatic += event["reason"] == "prepared_input_exceeds_limit"
            self.historical += event["reason"] == "historical_explicit_exception"
            self.identities.add((tuple(event["identity"]), event["action_index"]))

    def metrics(self):
        return dict(
            exclusion_statistics_start_step=self.start_step,
            excluded_action_occurrences_total=self.occurrences,
            unique_excluded_actions_total=len(self.identities),
            automatically_excluded_action_occurrences_total=self.automatic,
            historical_excluded_action_occurrences_total=self.historical,
        )


def action_size(item):
    """CPU metadata only; no tensor scalar reads or new Native encoding."""
    sequence, _, action, _, brep, _ = item
    tokens = action_input_tokens(sequence, action)
    entities = len(brep.face_keys) + len(brep.edge_keys) + len(brep.loose_edge_keys)
    return tokens, entities


def group_actions(items, policy, size_fn=action_size):
    """Keep execution/record order; reject an entire adjacent pair if too large."""
    groups, reasons = [], {"tokens": 0, "native": 0}
    for start in range(0, len(items), policy.batch_actions):
        pair = [
            item
            for item in items[start : start + policy.batch_actions]
            if item is not None
        ]
        # An empty group uses the existing DDP idle-anchor forward/backward.
        # None is emitted by the historical or measured oversized-unit policy.
        if len(pair) == 2:
            sizes = [size_fn(item) for item in pair]
            reason = (
                "tokens"
                if 2 * max(s[0] for s in sizes) > policy.max_padded_tokens
                else "native"
                if sum(s[1] for s in sizes) > policy.max_native_entities
                else None
            )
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


def action_optimizer_update(
    train_module,
    model,
    optimizer,
    scheduler,
    local_actions,
    *,
    prepare,
    policy,
    world_size,
    global_action_count,
    device,
    timing=None,
    size_fn=action_size,
    recovery=None,
    _recovery_items=None,
):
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
        with span(timing, "prepare_total"):
            items = (
                [prepare(action) for action in local_actions]
                if _recovery_items is None
                else _recovery_items
            )
            if recovery is not None and _recovery_items is None:
                recovery.begin(items)
            groups, reasons = group_actions(items, policy, size_fn=size_fn)
        if timing is not None:
            timing.rows.append(
                dict(
                    stage="action_metadata",
                    actions=[
                        dict(
                            identity=a[0],
                            action_index=a[1],
                            input_tokens=size_fn(item)[0] if item is not None else None,
                            native_entities=size_fn(item)[1]
                            if item is not None
                            else None,
                            excluded=item is None,
                        )
                        for a, item in zip(local_actions, items)
                    ],
                    group_sizes=[len(g) for g in groups],
                )
            )
    except Exception as exc:
        error = traceback.format_exc()
    with span(timing, "preparation_collective_wait"):
        rank_check(error, device, world_size, "action preparation")
    steps = torch.tensor(len(groups), device=device, dtype=torch.int64)
    if world_size > 1:
        with span(timing, "schedule_collective_wait"):
            dist.all_reduce(steps, op=dist.ReduceOp.MAX)
    steps = int(steps)
    detached = []
    for index in range(steps):
        group = groups[index] if index < len(groups) else []
        context = (
            train_module.no_sync()
            if world_size > 1 and index + 1 < steps
            else nullcontext()
        )
        with context:
            error = None
            try:
                with span(
                    timing,
                    "forward_native_qwen_heads",
                    group_index=index,
                    group_size=len(group),
                    actions=[
                        dict(
                            identity=a[0],
                            action_index=a[1],
                            input_tokens=size_fn(item)[0],
                            native_entities=size_fn(item)[1],
                        )
                        for a, item in zip(local_actions, items)
                        if any(item is member for member in group)
                    ]
                    if timing is not None
                    else [],
                ):
                    if recovery is not None:
                        recovery.current_group = group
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
                    # Failure-only diagnostics: preparation's last item is not
                    # necessarily the group that just ran (notably at record
                    # boundaries). Never add tensor readbacks on healthy steps.
                    module = getattr(train_module, "module", train_module)
                    evidence = dict(
                        group_index=index,
                        losses=output.detach().float().cpu().tolist(),
                        actions=[
                            dict(
                                identity=a[0],
                                action_index=a[1],
                                operation=item[1].get("operation"),
                                native_root=str(item[3]),
                            )
                            for a, item in zip(local_actions, items)
                            if any(item is member for member in group)
                        ],
                    )
                    details = getattr(module, "details", [])
                    if details and group:
                        evidence["loss_components"] = [
                            {
                                k: float(row[k])
                                for k in ("value_loss", "pointer_loss")
                                if k in row
                            }
                            for row in details[-len(group) :]
                        ]
                    error = "nonfinite action loss: " + json.dumps(evidence)
            except Exception as exc:
                error = traceback.format_exc()
            with span(timing, "forward_collective_wait", group_index=index):
                rank_check(error, device, world_size, "action forward")
            # DDP averages rank gradients; this is the global action mean even
            # for partial blocks, fallback groups and idle ranks.
            with span(timing, "backward_including_ddp", group_index=index):
                (output.sum() * (world_size / global_action_count)).backward()
        if group:
            detached.extend(output.detach().reshape(-1).unbind())
        del output
    # Do not let one rank step after another rank rejects a gradient. Checking
    # the returned norm permits a collective error before any optimizer update.
    with span(timing, "gradient_clipping"):
        try:
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=recovery is not None
            )
        except RuntimeError as exc:
            if recovery is None or "non-finite" not in str(exc):
                raise
            norm = torch.tensor(float("nan"), device=device)
    if recovery is not None:
        failed = torch.tensor(int(not bool(torch.isfinite(norm))), device=device)
        if world_size > 1:
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if bool(failed):
            if _recovery_items is not None:
                rank_check(
                    "nonfinite gradients after bounded singleton recovery",
                    device,
                    world_size,
                    "gradient recovery",
                )
            error = None
            try:
                retry_items = recovery.recover_gradients(
                    world_size / global_action_count
                )
            except Exception:
                error = traceback.format_exc()
            rank_check(error, device, world_size, "gradient isolation")
            result = action_optimizer_update(
                train_module,
                model,
                optimizer,
                scheduler,
                local_actions,
                prepare=prepare,
                policy=ActionBatchPolicy(
                    1, policy.max_padded_tokens, policy.max_native_entities
                ),
                world_size=world_size,
                global_action_count=global_action_count,
                device=device,
                timing=timing,
                size_fn=size_fn,
                recovery=recovery,
                _recovery_items=retry_items,
            )
            result["gradient_recovery"] = True
            return result
    with span(timing, "gradient_check_collective_wait"):
        rank_check(
            None if bool(torch.isfinite(norm)) else "nonfinite gradient norm",
            device,
            world_size,
            "gradient clipping",
        )
    with span(timing, "optimizer_scheduler"):
        # An all-rejected block must not apply Adam momentum/weight decay.
        effective = torch.tensor(
            sum(
                item is not None
                and (recovery is None or id(item) not in recovery.rejected)
                for item in items
            ),
            device=device,
        )
        if recovery is not None and world_size > 1:
            dist.all_reduce(effective)
        if recovery is None or bool(effective):
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
    losses = torch.stack(detached).cpu().tolist() if detached else []
    return dict(
        loss_sum=sum(losses),
        losses=losses,
        local_actions=len(items),
        excluded_actions=sum(item is None for item in items),
        batched_actions=sum(len(g) for g in groups if len(g) == 2),
        fallback_actions=sum(reasons.values()),
        fallback_reasons=reasons,
        singleton_actions=sum(len(g) for g in groups if len(g) == 1),
        local_forwards=len(groups),
        schedule_forwards=steps,
        idle_forwards=steps - len(groups) + sum(not g for g in groups),
        gradient_norm=float(norm),
        nonfinite_skipped=len(recovery.rejected) if recovery is not None else 0,
        optimizer_applied=recovery is None or bool(effective),
    )
