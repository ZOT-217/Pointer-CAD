"""Real Gloo reducers with tiny dynamic heads; no GPU or Qwen replicas."""

from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.utils import _to_kwargs

from models.crs_pointercad.sequence import ActionSpan
from scripts.pointer_v05_ddp import ActionLossModule, action_blocks
from pcad_extended.training.batching import (
    ActionBatchPolicy,
    action_optimizer_update,
    action_size,
    group_actions,
)
from test_pointer_v05_ddp import TinyPointer, toy_loss


def prepared(action, *, tokens=10, entities=0, failure=None):
    sequence = SimpleNamespace(
        conditioning_end=1,
        input_ids=torch.zeros(tokens, dtype=torch.long),
        action_boundaries=[ActionSpan(action, 1, tokens - 1)],
    )  # Last action includes the final token.
    brep = SimpleNamespace(face_keys=range(entities), edge_keys=(), loose_edge_keys=())
    return sequence, None, action, failure, brep, None


def test_guard_uses_exact_final_action_length_and_preserves_pair_order():
    items = [
        prepared(i, tokens=n, entities=e)
        for i, n, e in [(0, 10, 2), (1, 12, 3), (2, 15, 1), (3, 5, 1), (4, 8, 1)]
    ]
    assert action_size(items[1]) == (12, 3)
    groups, reasons = group_actions(items, ActionBatchPolicy(2, 24, 5))
    assert [[x[2] for x in g] for g in groups] == [[0, 1], [2], [3], [4]]
    assert reasons == {"tokens": 2, "native": 0}
    groups, reasons = group_actions(items[:2], ActionBatchPolicy(2, 24, 4))
    assert [len(g) for g in groups] == [1, 1] and reasons["native"] == 2
    assert [len(g) for g in group_actions(items, ActionBatchPolicy())[0]] == [1] * 5
    with pytest.raises(ValueError):
        ActionBatchPolicy(4)
    with pytest.raises(ValueError):
        ActionBatchPolicy(2, 0, 1)


def checked_loss(
    model, sequence, supervision, action, state, brep, *, visual_features=None
):
    if state == "forward":
        raise ValueError("injected forward failure")
    loss, metrics = toy_loss(
        model,
        sequence,
        supervision,
        action,
        state,
        brep,
        visual_features=visual_features,
    )
    if state == "loss":
        loss = loss * float("nan")
    return loss, metrics


def batch_loss(model, actions):
    return [
        checked_loss(model, *item[:5], visual_features=item[5])[0] for item in actions
    ]


def check_cuda_idle_arguments(module, args, kwargs):
    # Gloo normally skips CUDA DDP's input relocation. Exercise its real helper
    # for idle calls without allocating a GPU tensor. PyTorch 2.4.1 returns two
    # empty tuples for a no-argument forward, then DDP indexes element zero.
    if not args and "actions" not in kwargs:
        moved_args, moved_kwargs = _to_kwargs(
            args, kwargs, torch.device("cuda", 0), False
        )
        assert moved_args[0] == ()
        assert moved_kwargs[0] == {"action": None}


def make_model():
    torch.manual_seed(11)
    model = TinyPointer()
    wrapper = ActionLossModule(
        model, checked_loss, dummy_anchor="shared.weight", batch_loss_fn=batch_loss
    )
    ddp = DistributedDataParallel(
        wrapper, find_unused_parameters=True, broadcast_buffers=False
    )
    ddp.register_forward_pre_hook(check_cuda_idle_arguments, with_kwargs=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=1.0)
    return model, ddp, opt, sched


def worker(rank, store, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        model, ddp, opt, sched = make_model()
        torch.manual_seed(11)
        reference = TinyPointer()
        ref_opt = torch.optim.SGD(reference.parameters(), lr=0.001)
        actions = [("EDGE" if i < 2 else "FACE", float(i)) for i in range(9)]
        counts = []

        def prepare(action):
            # Only rank zero rejects its second pair. Rank one has an idle
            # final microstep: Owner/EDGE occurred only in its earlier graph.
            return prepared(action, entities=6 if action[1] == 6 else 0)

        for block, by_rank, cursor in action_blocks(actions, 8, 2):
            stats = action_optimizer_update(
                ddp,
                model,
                opt,
                sched,
                by_rank[rank],
                prepare=prepare,
                policy=ActionBatchPolicy(2, 2304, 4),
                world_size=2,
                global_action_count=len(block),
                device="cpu",
            )
            assert stats["schedule_forwards"] == (3 if cursor == 8 else 1)
            if cursor == 8:
                assert stats["fallback_actions"] == (2 if rank == 0 else 0)
            ref_opt.zero_grad(set_to_none=True)
            (
                sum(toy_loss(reference, None, None, a, None, None)[0] for a in block)
                / len(block)
            ).backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            expected = {
                n for n, p in reference.named_parameters() if p.grad is not None
            }
            assert expected == {
                n for n, p in model.named_parameters() if p.grad is not None
            }
            for n, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
                    torch.testing.assert_close(
                        p.grad,
                        dict(reference.named_parameters())[n].grad,
                        atol=2e-6,
                        rtol=2e-5,
                    )
            ref_opt.step()
            for n, p in model.named_parameters():
                torch.testing.assert_close(
                    p, dict(reference.named_parameters())[n], atol=2e-6, rtol=2e-5
                )
            counts.append(sched.last_epoch)
        assert counts == [1, 2]
        # Recreate wrappers after each intentional failure; no continuing with
        # an incomplete reducer iteration. All ranks must reject before step.
        failures = []
        for failure in ("prepare", "forward", "loss", "gradient"):
            m, d, o, s = make_model()
            initial = {n: p.detach().clone() for n, p in m.named_parameters()}

            def bad_prepare(action):
                if rank == 1 and failure == "prepare":
                    raise ValueError("injected preparation failure")
                return prepared(action, failure=failure if rank == 1 else None)

            hook = (
                m.shared.weight.register_hook(lambda g: g * float("nan"))
                if rank == 1 and failure == "gradient"
                else None
            )
            with pytest.raises(RuntimeError, match="failed on rank") as exc:
                action_optimizer_update(
                    d,
                    m,
                    o,
                    s,
                    actions[:2],
                    prepare=bad_prepare,
                    policy=ActionBatchPolicy(2),
                    world_size=2,
                    global_action_count=4,
                    device="cpu",
                )
            failures.append(str(exc.value))
            assert s.last_epoch == 0
            for n, p in m.named_parameters():
                assert torch.equal(p, initial[n])
            if hook is not None:
                hook.remove()
        gathered = [None] * 2
        dist.all_gather_object(gathered, failures)
        assert gathered[0] == gathered[1]
        torch.save(
            {"updates": counts, "failure_phases": failures},
            Path(output) / f"rank-{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_batch2_gloo_uneven_fallback_partial_idle_and_collective_failure(tmp_path):
    mp.spawn(worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        result = torch.load(tmp_path / f"rank-{rank}.pt", weights_only=True)
        assert result["updates"] == [1, 2] and len(result["failure_phases"]) == 4
