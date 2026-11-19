"""CPU checks for B4's action-level DDP contract; no Qwen weights or GPU."""

from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from scripts.pointer_v05_ddp import (
    ActionLossModule,
    RankConfig,
    action_blocks,
    configure_cuda,
    global_loss_factor,
    local_checkpoint_state,
    publish_checkpoint,
    rank_zero_call,
    restore_checkpoint,
)
from scripts import pointer_v05_ddp as distributed
from scripts.train_pointer_v05_ddp import emit, repair_metrics_tail, throughput_summary


ROOT = Path(__file__).resolve().parents[1]


class TinyPointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(3, 128)
        self.edge_owner_context = nn.Linear(128, 128, bias=False)
        nn.init.zeros_(self.edge_owner_context.weight)
        self.edge = nn.Linear(128, 1)
        self.face = nn.Linear(128, 1)
        self.register_buffer("rank_local_bn_state", torch.zeros(1))

    def forward(self, kind, features):
        hidden = self.shared(features)
        if kind == "EDGE":
            hidden = hidden + checkpoint(
                self.edge_owner_context, hidden, use_reentrant=False
            )
            return self.edge(hidden).squeeze()
        return self.face(hidden).squeeze()


def toy_loss(
    model, sequence, supervision, action, state, brep, *, visual_features=None
):
    kind, value = action
    features = torch.tensor([value + 1, value / 3, 1.0], dtype=torch.float32)
    prediction = model(kind, features)
    return (prediction - value / 5).square(), {}


def toy_actions():
    kinds = ("EDGE", "FACE", "FACE", "EDGE", "FACE", "EDGE", "EDGE", "FACE", "EDGE")
    return [(kind, float(i)) for i, kind in enumerate(kinds)]


def make_optimizer(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    return optimizer, scheduler


def metadata(model):
    return {
        "checkpoint_format": "cpu-ddp-test-v1",
        "world_size": 2,
        "local_world_size": 2,
        "global_actions_per_update": 4,
        "accumulation": 2,
        "trainable_shapes": {
            name: list(p.shape)
            for name, p in model.named_parameters()
            if p.requires_grad
        },
    }


def train_blocks(
    module, model, optimizer, scheduler, actions, rank, start=0, debug_path=None
):
    gradients = []
    for block, by_rank, cursor in action_blocks(actions, 4, 2, start):
        optimizer.zero_grad(set_to_none=True)
        local = by_rank[rank]
        microsteps = max(map(len, by_rank))
        for i in range(microsteps):
            item = local[i] if i < len(local) else None
            context = module.no_sync() if i + 1 < microsteps else nullcontext()
            with context:
                loss = module(action=item)
                (loss * global_loss_factor(2, len(block))).backward()
        if any(item[0] == "EDGE" for item in block):
            gradients.append(model.edge_owner_context.weight.grad.detach().clone())
        if debug_path is not None and cursor == 4 and rank == 0:
            torch.save(
                {
                    name: parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else None
                    for name, parameter in model.named_parameters()
                },
                debug_path,
            )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        yield cursor, gradients


def gloo_worker(rank_number, store, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + store, rank=rank_number, world_size=2
    )
    try:
        rank = RankConfig(rank_number, rank_number, 2, 2)
        torch.manual_seed(11)
        model = TinyPointer()
        ddp = DistributedDataParallel(
            ActionLossModule(model, toy_loss, dummy_anchor="shared.weight"),
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        optimizer, scheduler = make_optimizer(model)
        model.rank_local_bn_state.fill_(rank_number + 2)
        random.seed(100 + rank_number)
        np.random.seed(100 + rank_number)
        torch.manual_seed(100 + rank_number)
        actions = toy_actions()
        iterator = train_blocks(
            ddp,
            model,
            optimizer,
            scheduler,
            actions,
            rank_number,
            debug_path=Path(output) / "ddp-step1-grads.pt",
        )
        cursor, gradients = next(iterator)
        assert cursor == 4 and torch.count_nonzero(gradients[0]) > 0
        gradient = gradients[0].clone()
        gathered = [torch.zeros_like(gradient) for _ in range(2)]
        dist.all_gather(gathered, gradient)
        assert torch.equal(gathered[0], gathered[1])
        path = Path(output) / "step-00000001.pt"
        original_save = distributed.legacy.save_checkpoint

        def save_on_owner(*args):
            with (Path(output) / "checkpoint-writers.txt").open("a") as stream:
                stream.write(f"{rank_number}\n")
            return original_save(*args)

        distributed.legacy.save_checkpoint = save_on_owner
        publish_checkpoint(
            path,
            model,
            optimizer,
            scheduler,
            metadata(model),
            0,
            cursor,
            1,
            actions,
            rank,
        )
        distributed.legacy.save_checkpoint = original_save
        uninterrupted = list(iterator)
        assert uninterrupted[-1][0] == len(actions)
        uninterrupted_state = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }

        torch.manual_seed(11)
        resumed_model = TinyPointer()
        resumed = DistributedDataParallel(
            ActionLossModule(resumed_model, toy_loss, dummy_anchor="shared.weight"),
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        resumed_optimizer, resumed_scheduler = make_optimizer(resumed_model)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        epoch, restored_cursor, step = restore_checkpoint(
            saved,
            resumed_model,
            resumed_optimizer,
            resumed_scheduler,
            metadata(resumed_model),
            actions,
            rank,
        )
        assert (epoch, restored_cursor, step) == (0, 4, 1)
        assert resumed_model.rank_local_bn_state.item() == rank_number + 2
        assert resumed_scheduler.last_epoch == 1
        local_rng = saved["rng_by_rank"][rank_number]
        assert random.getstate() == local_rng["python"]
        assert np.array_equal(np.random.get_state()[1], local_rng["numpy"][1])
        assert torch.equal(torch.get_rng_state(), local_rng["cpu"])
        continued = list(
            train_blocks(
                resumed,
                resumed_model,
                resumed_optimizer,
                resumed_scheduler,
                actions,
                rank_number,
                restored_cursor,
            )
        )
        assert continued[-1][0] == len(actions)
        for name, expected in uninterrupted_state.items():
            assert torch.equal(expected, resumed_model.state_dict()[name]), name
        if rank_number == 0:
            torch.save(
                {
                    name: value
                    for name, value in resumed_model.state_dict().items()
                    if name != "rank_local_bn_state"
                },
                Path(output) / "ddp-final.pt",
            )
        rank_zero_call(
            rank, lambda: (Path(output) / "fixed-e1-owner.txt").write_text("rank 0\n")
        )
        (Path(output) / f"rank-{rank_number}.json").write_text(
            json.dumps(
                {
                    "cursor": continued[-1][0],
                    "steps": 3,
                    "bn": resumed_model.rank_local_bn_state.item(),
                }
            )
        )
    finally:
        dist.destroy_process_group()


def test_rank_config_maps_torchrun_environment_and_rejects_invalid_values():
    assert RankConfig.from_env({}) == RankConfig(0, 0, 1, 1)
    env = {
        "RANK": "9",
        "LOCAL_RANK": "1",
        "WORLD_SIZE": "16",
        "LOCAL_WORLD_SIZE": "8",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29999",
    }
    assert RankConfig.from_env(env) == RankConfig(9, 1, 16, 8)
    with pytest.raises(ValueError, match="rank/local-rank"):
        RankConfig.from_env({**env, "LOCAL_RANK": "8"})
    with pytest.raises(ValueError, match="torchrun environment"):
        RankConfig.from_env(
            {key: value for key, value in env.items() if key != "MASTER_ADDR"}
        )
    calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 8,
        set_device=lambda index: calls.append(index),
    )
    assert configure_cuda(RankConfig(9, 1, 16, 8), cuda) == torch.device("cuda", 1)
    assert calls == [1]
    with pytest.raises(RuntimeError, match="one visible CUDA device"):
        configure_cuda(
            RankConfig(1, 1, 16, 8),
            SimpleNamespace(is_available=lambda: True, device_count=lambda: 7),
        )


def test_checkpoint_captures_only_selected_cuda_rng(monkeypatch):
    state = torch.arange(8, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: state)
    monkeypatch.setattr(
        torch.cuda, "get_rng_state_all", lambda: pytest.fail("all-device RNG capture")
    )
    assert torch.equal(local_checkpoint_state(TinyPointer())["cuda"], state)


def test_metrics_repair_preserves_complete_rows_and_removes_partial_tail(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"phase":"optimizer","global_step":1}\n{"phase":"optim')
    repair_metrics_tail(path)
    emit(path, {"phase": "optimizer", "global_step": 2})
    assert [
        json.loads(line)["global_step"] for line in path.read_text().splitlines()
    ] == [1, 2]
    path.write_bytes(b'{"phase":"optimizer","global_step":1}')
    repair_metrics_tail(path)
    assert path.read_bytes().endswith(b"\n")


@pytest.mark.parametrize(
    "world,global_batch", [(1, 8), (2, 8), (4, 8), (8, 8), (16, 16)]
)
def test_action_blocks_cover_global_order_and_short_final_batch(world, global_batch):
    actions = list(range(global_batch * 2 + 1))
    blocks = list(action_blocks(actions, global_batch, world))
    assert [cursor for _, _, cursor in blocks] == [
        global_batch,
        global_batch * 2,
        len(actions),
    ]
    for block, by_rank, _ in blocks:
        assert sorted(action for local in by_rank for action in local) == block
        assert max(map(len, by_rank)) - min(map(len, by_rank)) <= 1
        assert sum(1 for local in by_rank for _ in local) == len(block)
        assert math.isclose(
            sum(global_loss_factor(world, len(block)) / world for _ in block), 1.0
        )
    assert (
        list(action_blocks(actions, global_batch, world, global_batch))[0][0]
        == actions[global_batch : 2 * global_batch]
    )
    with pytest.raises(ValueError, match="optimizer boundary"):
        list(action_blocks(actions, global_batch, world, 1))


def test_gloo_checkpointed_variable_heads_and_exact_resume(tmp_path):
    store = str(tmp_path / "gloo-store")
    mp.spawn(gloo_worker, args=(store, str(tmp_path)), nprocs=2, join=True)
    saved = torch.load(
        tmp_path / "step-00000001.pt", map_location="cpu", weights_only=False
    )
    assert saved["global_step"] == 1 and saved["cursor"] == 4
    assert len(saved["rng_by_rank"]) == 2
    assert (tmp_path / "checkpoint-writers.txt").read_text() == "0\n"
    assert all(not key.startswith("module.") for key in saved["model"])
    assert (tmp_path / "fixed-e1-owner.txt").read_text() == "rank 0\n"
    assert [
        json.loads((tmp_path / f"rank-{i}.json").read_text()) for i in range(2)
    ] == [{"cursor": 9, "steps": 3, "bn": 2.0}, {"cursor": 9, "steps": 3, "bn": 3.0}]
    torch.manual_seed(11)
    reference = TinyPointer()
    reference_optimizer, reference_scheduler = make_optimizer(reference)
    ddp_gradients = torch.load(
        tmp_path / "ddp-step1-grads.pt", map_location="cpu", weights_only=False
    )
    for block, _, _ in action_blocks(toy_actions(), 4, 2):
        reference_optimizer.zero_grad(set_to_none=True)
        (
            sum(
                toy_loss(reference, None, None, action, None, None)[0]
                for action in block
            )
            / len(block)
        ).backward()
        if block[0] == toy_actions()[0]:
            for name, parameter in reference.named_parameters():
                delta = (ddp_gradients[name] - parameter.grad).abs().max().item()
                assert delta < 1e-4, (name, delta)
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        reference_optimizer.step()
        reference_scheduler.step()
    final = torch.load(
        tmp_path / "ddp-final.pt", map_location="cpu", weights_only=False
    )
    for name, value in final.items():
        assert torch.allclose(
            value, reference.state_dict()[name], atol=1e-5, rtol=1e-5
        ), name
    with pytest.raises(ValueError, match="cannot resume world_size=2 with 4"):
        restore_checkpoint(
            saved,
            None,
            None,
            None,
            {**saved["metadata"], "world_size": 4},
            toy_actions(),
            RankConfig(0, 0, 4, 2),
        )


def test_legacy_single_gpu_launcher_remains_available():
    launch = (ROOT / "config/pointer_v05_owner_state_context_acp.sh").read_text()
    assert "scripts/train_pointer_v05_scaleup.py" in launch
    assert "--accumulation 8" in launch


@pytest.mark.parametrize(
    "preset,world,global_batch",
    [("single_gpu", 1, 8), ("ddp2", 2, 8), ("ddp4", 4, 8), ("ddp8", 8, 8)],
)
def test_trial_launcher_preset_is_continuous_and_isolated(
    tmp_path, preset, world, global_batch
):
    spy = tmp_path / "python-spy"
    spy.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "open(os.environ['B4_TEST_ARGS'], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    spy.chmod(0o755)
    seen = tmp_path / "args.json"
    env = {
        **os.environ,
        "B4_DDP_PYTHON_BIN": str(spy),
        "B4_DDP_OUTPUT_ROOT": str(tmp_path / "outputs"),
        "B4_TEST_ARGS": str(seen),
    }
    result = subprocess.run(
        ["bash", str(ROOT / "config/pointer_v05_ddp_acp.sh"), preset],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(seen.read_text())
    assert f"--nproc_per_node={world}" in args and "--standalone" in args
    assert args[args.index("--global-actions-per-update") + 1] == str(global_batch)
    assert args[args.index("--max-steps") + 1] == "80"
    assert args[args.index("--checkpoint-every") + 1] == "40"
    assert args[args.index("--eval-every") + 1] == "80"
    assert "pause" not in " ".join(args)
    assert args[args.index("--output") + 1].endswith(
        f"pilot128-trial-{preset}-owner-state-context"
    )


def test_ddp16_requires_real_rendezvous_values(tmp_path):
    script = str(ROOT / "config/pointer_v05_ddp_acp.sh")
    env = {**os.environ, "B4_DDP_OUTPUT_ROOT": str(tmp_path)}
    result = subprocess.run(
        ["bash", script, "ddp16"], env=env, capture_output=True, text=True
    )
    assert result.returncode != 0 and "B4_DDP_NODE_RANK" in result.stderr


def test_ddp16_uses_supplied_two_node_rendezvous(tmp_path):
    spy = tmp_path / "python-spy"
    spy.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "open(os.environ['B4_TEST_ARGS'], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    spy.chmod(0o755)
    seen = tmp_path / "args.json"
    env = {
        **os.environ,
        "B4_DDP_PYTHON_BIN": str(spy),
        "B4_DDP_OUTPUT_ROOT": str(tmp_path / "outputs"),
        "B4_TEST_ARGS": str(seen),
        "B4_DDP_NODE_RANK": "1",
        "B4_DDP_MASTER_ADDR": "127.0.0.1",
        "B4_DDP_MASTER_PORT": "29999",
    }
    result = subprocess.run(
        ["bash", str(ROOT / "config/pointer_v05_ddp_acp.sh"), "ddp16"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(seen.read_text())
    assert all(
        value in args
        for value in (
            "--nnodes=2",
            "--nproc_per_node=8",
            "--node_rank=1",
            "--master_addr=127.0.0.1",
            "--master_port=29999",
        )
    )
    assert "--standalone" not in args
    assert args[args.index("--global-actions-per-update") + 1] == "16"


def test_throughput_excludes_startup_checkpoint_and_e1_and_deduplicates_retries(
    tmp_path,
):
    metrics = tmp_path / "metrics.jsonl"
    rows = [
        {"phase": "startup", "seconds": 100.0},
        {
            "phase": "optimizer",
            "global_step": 1,
            "global_actions": 8,
            "training_step_seconds": 2.0,
            "owner_gradient_ranks": 0,
        },
        {
            "phase": "optimizer",
            "global_step": 1,
            "global_actions": 8,
            "training_step_seconds": 1.0,
            "owner_gradient_ranks": 1,
        },
        {
            "phase": "optimizer",
            "global_step": 2,
            "global_actions": 8,
            "training_step_seconds": 3.0,
            "owner_gradient_ranks": 0,
        },
        {"phase": "checkpoint", "global_step": 1, "seconds": 4.0},
        {"phase": "checkpoint", "global_step": 2, "seconds": 5.0},
        {
            "phase": "fixed_eval_timing",
            "global_step": 2,
            "seconds": 10.0,
            "reused_report": False,
        },
        {
            "phase": "fixed_eval_timing",
            "global_step": 2,
            "seconds": 0.1,
            "reused_report": True,
        },
    ]
    metrics.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    summary = throughput_summary(metrics, 2)
    assert summary == {
        "optimizer_updates": 2,
        "global_actions": 16,
        "owner_gradient_updates": 1,
        "training_only_seconds": 4.0,
        "training_only_optimizer_steps_per_second": 0.5,
        "training_only_global_actions_per_second": 4.0,
        "checkpoint_save_seconds": 9.0,
        "fixed_e1_seconds": 10.0,
    }
