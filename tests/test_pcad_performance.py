"""Optimized execution must preserve action losses, gradients and typed feedback."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from pcad_extended.networks.model import PCADModel
from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.representation.grammar import encode, TOKEN_ID
from pcad_extended.representation.geometry_codec import tagged as T
from pcad_extended.conditioning.pointcloud import PointCloud, PointCloudConditioner
from pcad_extended.training.performance import ActionLossModule, action_size
from pcad_extended.training.sampling import (
    record_action_order,
    action_blocks,
    fixed_validation_actions,
)
from pcad_extended.training.batching import (
    ActionBatchPolicy,
    action_optimizer_update,
    group_actions,
)
from test_pcad_rgb_point import Backbone, Encoder

KEYS = [
    dict(kind=k, owner="body_000001", local_index=i)
    for k in ("EDGE", "FACE")
    for i in range(3)
]
SNAPSHOT = {
    "candidate_banks": {
        k: [x for x in KEYS if x["kind"] == k] for k in ("EDGE", "FACE")
    }
}


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.vectors = nn.Parameter(torch.randn(6, 128))

    def forward(self, *args):
        return {key_string(k): v for k, v in zip(KEYS, self.vectors)}


class CountingEncoder(Encoder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, cloud):
        self.calls += 1
        return super().forward(cloud)


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4), requires_grad=False)
        self.calls = 0

    def forward(self, pixels, grid_thw):
        self.calls += 1
        return SimpleNamespace(pooler_output=self.weight[None] * pixels.sum())


def model_and_items(point=True):
    torch.manual_seed(101)
    m = PCADModel(Backbone())
    m.geometry = Geometry()
    m.backbone.model = nn.Module()
    m.backbone.model.visual = Visual()
    m.backbone.requires_grad_(False)
    if point:
        m.point_conditioner = PointCloudConditioner(
            CountingEncoder(), 3, hidden_size=4, token_count=2
        )
    inputs = {
        "input_ids": torch.tensor([[2, 1, 1, 0]] if point else [[2, 0]]),
        "pixel_values": torch.ones(1),
        "image_grid_thw": torch.ones(1, 3, dtype=torch.long),
        "point_start": 1,
        "point_count": 2 if point else 0,
    }
    if point:
        inputs["point_cloud"] = PointCloud(
            torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]])
        )
    edge = SNAPSHOT["candidate_banks"]["EDGE"]
    face = SNAPSHOT["candidate_banks"]["FACE"]
    nodes = [
        T("sf", radius=0.2, edges=[edge[2], edge[0]]),
        {
            "tag": "<sc>",
            "value": T(
                "td",
                distance_one=0.1,
                distance_two=0.2,
                pairs=[
                    dict(edge=edge[1], face=face[2]),
                    dict(edge=edge[0], face=face[0]),
                ],
            ),
        },
    ]
    payloads = []
    for node in nodes:
        payload, _ = encode(node)
        payload["operation"] = "Fillet" if not payloads else "Chamfer"
        payloads.append(payload)
    payloads.append(
        dict(value_ids=[TOKEN_ID["<em>"]], pointer_values=["NA"], operation="End")
    )
    return m, [(inputs, p, SNAPSHOT, ".") for p in payloads]


def language(backbone, embeddings, mask, positions):
    # Actual causal row independence and padding handling, with trainable inputs.
    return SimpleNamespace(last_hidden_state=(embeddings * mask[:, :, None]).cumsum(1))


def patches():
    target = "pcad_extended.networks.qwen35."
    return patch(target + "position_ids", return_value=None), patch(
        target + "language_forward", side_effect=language
    )


@pytest.mark.parametrize("point", [False, True])
def test_ragged_batch_matches_single_losses_gradients_and_masks(point):
    m, items = model_and_items(point)
    reference = deepcopy(m)
    p1, p2 = patches()
    with p1, p2:
        singles = [reference(*item, collect_metrics=False)[0] for item in items[:2]]
        sum(singles).backward()
        losses, details = m(actions=items[:2], collect_metrics=False)
        losses.sum().backward()
        torch.testing.assert_close(losses, torch.stack(singles), rtol=1e-6, atol=1e-6)
        for name, param in m.named_parameters():
            expected = dict(reference.named_parameters())[name].grad
            if expected is None:
                assert param.grad is None
            else:
                torch.testing.assert_close(param.grad, expected, rtol=2e-5, atol=2e-5)
        assert all("token_correct" not in d for d in details)
        # An End row is much shorter than the other row; no padded CE targets.
        end_loss, _ = m(*items[2])
        mixed, _ = m(actions=[items[0], items[2]])
        torch.testing.assert_close(mixed[1], end_loss)
        prepared = m.prepare_action(*items[0])
        assert [x[3] for x in prepared["slots"]] == [[2, 0], [0]]
        paired = m.prepare_action(*items[1])
        assert [x[3] for x in paired["slots"]] == [[1], [2], [0], [0]]


def test_cache_reuses_only_frozen_features_across_optimizer_updates():
    m, items = model_and_items()
    inputs = items[0][0]
    m.encode_conditioning(inputs)
    assert m.point_conditioner.encoder.calls == 1 and m.backbone.model.visual.calls == 1
    assert all(not x.requires_grad for x in inputs["point_regions"])
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.001)
    p1, p2 = patches()
    with p1, p2:
        for _ in range(2):
            opt.zero_grad()
            loss, _ = m(*items[0], collect_metrics=False)
            loss.backward()
            for module in (
                m.point_conditioner.feature_projector,
                m.point_conditioner.coordinate_projector,
            ):
                assert (
                    sum(float(p.grad.square().sum()) for p in module.parameters()) > 0
                )
            assert all(p.grad is None for p in m.point_conditioner.encoder.parameters())
            opt.step()
        cached, _ = m(*items[0])
        fresh_inputs = {
            k: v
            for k, v in inputs.items()
            if k not in ("point_regions", "visual_features")
        }
        fresh, _ = m(fresh_inputs, *items[0][1:])
        torch.testing.assert_close(cached, fresh)
    assert m.point_conditioner.encoder.calls == 2 and m.backbone.model.visual.calls == 2


def test_record_order_resume_and_pair_guards():
    rows = [
        {"identity": ["s", str(i)], "actions": n} for i, n in enumerate([2, 5, 1, 7])
    ]
    order = record_action_order(rows, 0, 19)
    assert sorted(order) == [
        (ri, ai) for ri, row in enumerate(rows) for ai in range(row["actions"] + 1)
    ]
    for ri, row in enumerate(rows):
        positions = [i for i, x in enumerate(order) if x[0] == ri]
        assert positions == list(range(min(positions), max(positions) + 1))
        assert [order[i][1] for i in positions] == list(range(row["actions"] + 1))
    assert [x for block, _, _ in action_blocks(order, 8, 2, 8) for x in block] == order[
        8:
    ]
    _, items = model_and_items(False)
    sizes = [action_size(i) for i in items[:2]]
    groups, reasons = group_actions(
        items[:2],
        ActionBatchPolicy(2, 2 * max(n for n, _ in sizes), 12),
        size_fn=action_size,
    )
    assert [len(g) for g in groups] == [2]
    groups, reasons = group_actions(
        items[:2], ActionBatchPolicy(2, 1, 12), size_fn=action_size
    )
    assert [len(g) for g in groups] == [1, 1] and reasons["tokens"] == 2


def ddp_worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        model, items = model_and_items(False)
        reference = deepcopy(model)
        wrapper = ActionLossModule(model)
        ddp = DistributedDataParallel(
            wrapper, find_unused_parameters=True, broadcast_buffers=False
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        refopt = torch.optim.SGD(reference.parameters(), lr=0.001)
        actions = list(range(9))
        p1, p2 = patches()
        with p1, p2:
            for block, local, cursor in action_blocks(actions, 8, 2):
                wrapper.reset()

                def prepare(i):
                    item = items[i % 3]
                    if i == 6:
                        return (
                            item[0],
                            item[1],
                            {
                                "candidate_banks": {
                                    **SNAPSHOT["candidate_banks"],
                                    "BODY": [{}] * 30,
                                }
                            },
                            ".",
                        )
                    return item

                result = action_optimizer_update(
                    ddp,
                    model,
                    opt,
                    None,
                    local[rank],
                    prepare=prepare,
                    policy=ActionBatchPolicy(2, 2304, 20),
                    world_size=2,
                    global_action_count=len(block),
                    device="cpu",
                    size_fn=action_size,
                )
                refopt.zero_grad()
                losses = [
                    reference(*items[i % 3], collect_metrics=False)[0] for i in block
                ]
                (sum(losses) / len(block)).backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
                refopt.step()
                for name, p in model.named_parameters():
                    torch.testing.assert_close(
                        p,
                        dict(reference.named_parameters())[name],
                        rtol=2e-5,
                        atol=2e-5,
                    )
                if cursor == 8:
                    assert result["schedule_forwards"] == 3
                if cursor == 9:
                    assert result["local_actions"] == (1 if rank == 1 else 0)
    finally:
        dist.destroy_process_group()


def test_actual_pcad_wrapper_ddp_batch2_fallback_and_partial_idle(tmp_path):
    mp.spawn(ddp_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


def test_fixed_validation_sample_is_reproducible_and_does_not_change_train_order():
    actions = [(r, a) for r in range(100) for a in range(6)]
    sample = fixed_validation_actions(actions, 20261103)
    assert len(sample) == 256 and len(set(sample)) == 256
    assert sample == fixed_validation_actions(actions, 20261103)
    assert set(sample) <= set(actions)
    assert sample == sorted(sample)


def test_nonfinite_error_identifies_actual_forward_group_before_optimizer_step():
    model, items = model_and_items(point=False)
    wrapper = ActionLossModule(model)
    wrapper.details = [
        dict(value_loss=torch.tensor(float("nan")), pointer_loss=torch.tensor(0.0))
    ] * 2
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    pairs = [(7, 22), (7, 26)]
    with (
        patch.object(
            wrapper, "forward", return_value=torch.tensor([1.0, float("nan")])
        ),
        patch.object(optimizer, "step") as step,
    ):
        with pytest.raises(RuntimeError, match="nonfinite action loss") as exc:
            action_optimizer_update(
                wrapper,
                model,
                optimizer,
                None,
                pairs,
                prepare=lambda pair: items[pairs.index(pair)],
                policy=ActionBatchPolicy(2, 2304, 1024),
                world_size=1,
                global_action_count=2,
                device="cpu",
                size_fn=action_size,
            )
        message = str(exc.value)
        assert (
            '"group_index": 0' in message
            and '"action_index": 22' in message
            and '"action_index": 26' in message
        )
        assert '"loss_components"' in message
        step.assert_not_called()
