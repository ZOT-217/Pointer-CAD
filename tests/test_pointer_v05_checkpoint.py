import random
import torch

from models.crs_pointercad import CRSExpandedPointerCAD
from models.crs_pointercad.action_order import order_digest
from scripts.train_provisional_v2_vlm import checkpoint, resume
from scripts.train_pointer_v05_vlm import verify_resume_state, CHECKPOINT


def test_v05_restores_model_optimizer_scheduler_rng_and_stream_position(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: None)
    random.seed(3)
    torch.manual_seed(3)
    model = CRSExpandedPointerCAD(
        hidden_dim=16, use_native_brep=False, numeric_profile="v05"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    next(model.parameters()).square().mean().backward()
    optimizer.step()
    scheduler.step()
    metadata = {
        "checkpoint_format": CHECKPOINT,
        "accumulation": 1,
        "world_size": 1,
        "trainable_shapes": {
            n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad
        },
    }
    order = [(("d", "s", "0", "v0"), a) for a in (0, 1)]
    path = tmp_path / "checkpoint.pt"
    checkpoint(path, model, optimizer, scheduler, metadata, 0, 1, 1, order, 0, 1)
    saved = torch.load(path, weights_only=False)
    expected = (random.random(), torch.rand(2))
    with torch.no_grad():
        next(model.parameters()).add_(3)
    optimizer.param_groups[0]["lr"] = 0.4
    epoch, cursor, step = resume(path, model, optimizer, scheduler, metadata, order, 0)
    assert epoch == 0 and cursor == step == 1
    assert set(
        verify_resume_state(
            saved, model, optimizer, scheduler, cursor, step, order
        ).values()
    ) == {"EXACT"}
    assert expected[0] == random.random()
    assert torch.equal(expected[1], torch.rand(2))
