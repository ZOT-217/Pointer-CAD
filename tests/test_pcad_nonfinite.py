"""Numerical recovery must preserve good gradients and DDP rank schedules."""

from copy import deepcopy
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from pcad_extended.networks.geometry_encoder import restore_native_buffers
from datetime import timedelta

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from pcad_extended.training.nonfinite import ActionRecovery
from pcad_extended.training.performance import ActionLossModule
from pcad_extended.training.batching import ActionBatchPolicy, action_optimizer_update


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return g * float("nan")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.2))
        self.unused = nn.Parameter(torch.tensor(0.3))
        self.bn = nn.BatchNorm1d(2)

    def forward(
        self,
        inputs=None,
        payload=None,
        snapshot=None,
        native_root=None,
        *,
        actions=None,
        collect_metrics=False,
    ):
        if actions is not None:
            rows = [self(*item) for item in actions]
            return torch.stack([r[0] for r in rows]), [r[1] for r in rows]
        if inputs is None:
            return self.weight * 0, {}
        x = torch.tensor([[1.0, 2.0], [3.0, 5.0]]) * payload["value"]
        if payload.get("bad") == "forward":
            x = x * float("nan")
        y = (
            checkpoint(
                self.bn,
                x,
                use_reentrant=False,
                context_fn=lambda: (nullcontext(), restore_native_buffers(self.bn)),
            )
            if getattr(self, "use_checkpoint", False)
            else self.bn(x)
        )
        loss = (y * self.weight - 0.6).square().mean()
        if payload.get("bad") == "gradient":
            loss = BadGradient.apply(loss)
        if payload.get("bad") == "parameters":
            with torch.no_grad():
                self.weight.fill_(float("nan"))
            loss = loss * float("nan")
        return loss, dict(value_loss=loss, pointer_loss=loss * 0)


def item(value, bad=None):
    return ({}, dict(value=value, bad=bad), {}, ".")


def update(model, items, *, rank=0, world=1, wrapped=None, optimizer=None):
    wrapper = wrapped.module if isinstance(wrapped, DDP) else ActionLossModule(model)
    wrapper.reset()
    events = []
    recovery = ActionRecovery(
        wrapper, lambda it, why: events.append((it[1]["value"], why))
    )
    opt = optimizer or torch.optim.SGD(model.parameters(), lr=0.01)
    result = action_optimizer_update(
        wrapped or wrapper,
        model,
        opt,
        None,
        list(range(len(items))),
        prepare=lambda i: items[i],
        policy=ActionBatchPolicy(2),
        world_size=world,
        global_action_count=4 if world > 1 else max(len(items), 1),
        device="cpu",
        size_fn=lambda _: (1, 1),
        recovery=recovery,
    )
    return result, events, wrapper


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("bad", ["forward", "gradient"])
@pytest.mark.parametrize("bad_first", [True, False])
def test_skip_single_action_preserves_good_member_and_bn(bad, bad_first, checkpointed):
    model = Model()
    model.use_checkpoint = checkpointed
    reference = deepcopy(model)
    good = item(2)
    broken = item(3, bad)
    items = [broken, good] if bad_first else [good, broken]
    result, events, wrapper = update(model, items)
    opt = torch.optim.SGD(reference.parameters(), lr=0.01)
    (reference(*good)[0] / 2).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    opt.step()
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, reference.state_dict()[k])
    assert (
        result["nonfinite_skipped"] == 1
        and len(events) == 1
        and len(wrapper.details) == 1
    )
    assert result["optimizer_applied"]


def test_all_bad_does_not_apply_adam_momentum_or_weight_decay():
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    update(model, [item(1), item(2)], optimizer=opt)
    state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(opt.state_dict())
    result, events, _ = update(
        model, [item(1, "forward"), item(2, "gradient")], optimizer=opt
    )
    assert result["nonfinite_skipped"] == 2 and not result["optimizer_applied"]
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, state[k])
    for key, value in opt.state_dict()["state"].items():
        for name, t in value.items():
            torch.testing.assert_close(t, optimizer_state["state"][key][name])


def test_nonfinite_parameters_stop_without_optimizer_update():
    model = Model()
    with pytest.raises(RuntimeError, match="nonfinite model parameters"):
        update(model, [item(1, "parameters")])


def worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        for bad in ["forward", "gradient"]:
            model = Model()
            ref = deepcopy(model)
            wrapped = DDP(
                ActionLossModule(model),
                find_unused_parameters=True,
                broadcast_buffers=False,
            )
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            # Rank0 bad first or last accumulation group; rank1 healthy or idle.
            for local in [
                ([item(1, bad), item(2), item(3)], [item(4)]),
                ([item(1), item(2, bad)], []),
                ([item(1, bad)], [item(2, bad)]),
            ]:
                before = deepcopy(model.state_dict())
                result, events, _ = update(
                    model,
                    local[rank],
                    rank=rank,
                    world=2,
                    wrapped=wrapped,
                    optimizer=opt,
                )
                ref.load_state_dict(before)
                ref.zero_grad(set_to_none=True)
                refopt = torch.optim.SGD(ref.parameters(), lr=0.01)
                good = [it for group in local for it in group if not it[1]["bad"]]
                if good:
                    (sum(ref(*it)[0] for it in good) / 4).backward()
                    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
                    refopt.step()
                for k, p in model.named_parameters():
                    torch.testing.assert_close(p, dict(ref.named_parameters())[k])
                assert result["nonfinite_skipped"] == sum(
                    bool(it[1]["bad"]) for it in local[rank]
                )
                assert all(torch.isfinite(b).all() for b in model.buffers())
                # The only committed BN forwards are local healthy actions.
                assert model.bn.num_batches_tracked == before[
                    "bn.num_batches_tracked"
                ] + sum(not it[1]["bad"] for it in local[rank])
    finally:
        dist.destroy_process_group()


def test_two_rank_recovery_accumulation_partial_idle(tmp_path):
    mp.spawn(worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


def test_validation_reports_actual_denominators():
    from pcad_extended.training.train import validate

    class MetricModel(Model):
        def forward(self, *args, **kwargs):
            loss, detail = super().forward(*args, **kwargs)
            detail.update(
                token_correct=2,
                token_count=4,
                pointer_correct=1,
                pointer_events=2,
                first_prediction=0,
                depth_eligible=False,
                depth_loss=0.0,
            )
            return loss, detail

    class Corpus:
        actions = [(0, 0), (0, 1), (1, 0)]

        def item(self, ri, ai):
            row = item(ri + ai + 1, "forward" if ai else None)
            row[1]["value_ids"] = [0]
            row[2]["active_bodies"] = ["b"] if ri else []
            return row, 1

    class Distributed:
        device = torch.device("cpu")
        rank = 0
        world = 1

        def gather(self, value):
            return [value]

        def sum(self, value):
            return value

    model = MetricModel()
    events = []
    before = deepcopy(model.state_dict())
    result = validate(
        model, Corpus(), Distributed(), on_skip=lambda *args: events.append(args)
    )
    assert (
        result["scheduled_actions"] == 3
        and result["actions"] == 2
        and result["skipped"] == 1
    )
    assert (
        result["token_count"] == 8
        and result["pointer_events"] == 4
        and len(events) == 1
    )
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k])
