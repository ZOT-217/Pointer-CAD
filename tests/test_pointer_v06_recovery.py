"""CPU regression checks for the two observed Train8K interruption causes."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from models.crs_pointercad.action_order import order_digest
from scripts.pointer_v05_ddp import (
    RankConfig,
    local_checkpoint_state,
    restore_checkpoint,
)
from scripts.train_provisional_v2_vlm import save_checkpoint


@pytest.mark.parametrize("rank_number", [0, 1])
def test_resume_shared_bn_aliases_uses_rank_local_state(
    tmp_path, monkeypatch, rank_number
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = nn.Module()
    model.edge_fuse = nn.BatchNorm1d(2)
    model.graph_encoder = nn.Module()
    model.graph_encoder.fuse = model.edge_fuse
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    model.edge_fuse.weight.sum().backward()
    optimizer.step()
    scheduler.step()
    states = []
    for rank in range(2):
        model.edge_fuse.running_mean.fill_(rank + 2)
        model.edge_fuse.running_var.fill_(rank + 3)
        model.edge_fuse.num_batches_tracked.fill_(rank + 4)
        states.append(local_checkpoint_state(model))
    model.edge_fuse.running_mean.copy_(states[0]["buffers"]["edge_fuse.running_mean"])
    model.edge_fuse.running_var.copy_(states[0]["buffers"]["edge_fuse.running_var"])
    model.edge_fuse.num_batches_tracked.copy_(
        states[0]["buffers"]["edge_fuse.num_batches_tracked"]
    )
    metadata = {
        "checkpoint_format": "alias-test",
        "world_size": 2,
        "local_world_size": 2,
        "global_actions_per_update": 2,
        "trainable_shapes": {n: list(p.shape) for n, p in model.named_parameters()},
    }
    order = [(("test", "sample", "000", "v000"), action) for action in range(4)]
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        metadata,
        0,
        2,
        1,
        order_digest(order),
        order_digest(order[:2]),
        states,
    )
    saved = torch.load(path, weights_only=False)
    resumed = deepcopy(model)
    restored_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-4)
    restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        restored_optimizer, T_max=10
    )
    rank = RankConfig(rank_number, rank_number, 2, 2)
    assert restore_checkpoint(
        saved, resumed, restored_optimizer, restored_scheduler, metadata, order, rank
    ) == (0, 2, 1)
    assert restored_scheduler.last_epoch == 1
    for name, buffer in resumed.named_buffers(remove_duplicate=False):
        canonical = name.replace("graph_encoder.fuse.", "edge_fuse.")
        assert torch.equal(buffer, states[rank_number]["buffers"][canonical])
    assert resumed.graph_encoder.fuse is resumed.edge_fuse
    assert np.array_equal(np.random.get_state()[1], states[rank_number]["numpy"][1])
    # Ordinary model mismatches must still fail the exact-restoration check.
    resumed.load_state_dict = (
        lambda *args, **kwargs: nn.modules.module._IncompatibleKeys([], [])
    )
    with torch.no_grad():
        resumed.edge_fuse.weight.add_(1)
    with pytest.raises(ValueError, match="model restoration is not exact"):
        restore_checkpoint(
            saved,
            resumed,
            restored_optimizer,
            restored_scheduler,
            metadata,
            order,
            rank,
        )


@pytest.mark.parametrize("faces", [1, 3])
@pytest.mark.parametrize("training", [False, True])
def test_face_only_brep_keeps_face_outputs_and_empty_edge_outputs(faces, training):
    import dgl
    from pcad_extended.networks.brep import UVNetEmbedder

    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = UVNetEmbedder(12, 8, 8, 8, 16).train(training)
    for layer in model.graph_encoder.edge_conv_layers:
        layer.need_attention_weights = False
    graph = dgl.graph(([], []), num_nodes=faces)
    graph.ndata["x"] = torch.randn(faces, 8, 8, 8)
    graph.edata["x"] = torch.empty(0, 8, 12)
    curve, surface, curve_features, surface_features = model(graph)
    assert (
        len(curve) == len(surface) == len(curve_features) == len(surface_features) == 1
    )
    assert curve[0].shape == (0, 8) and curve_features[0].shape == (0, 16)
    assert surface[0].shape == (faces, 8) and surface_features[0].shape == (faces, 16)
    loss = surface[0].square().sum() + surface_features[0].square().sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    # Empty branches must not update BatchNorm statistics or consume examples.
    assert model.curv_encoder.conv1[1].num_batches_tracked.item() == 0
    assert model.edge_fuse.fc[1].num_batches_tracked.item() == 0
    assert model.surf_encoder.conv1[1].num_batches_tracked.item() == int(training)
