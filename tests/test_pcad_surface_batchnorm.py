import torch
from pcad_extended.networks.batchnorm import SurfaceInputBatchNorm
from pcad_extended.networks.geometry_encoder import restore_native_buffers


def test_ordinary_inputs_preserve_batchnorm_and_gradients():
    torch.manual_seed(18)
    old = torch.nn.BatchNorm2d(3)
    new = SurfaceInputBatchNorm(3)
    new.load_state_dict(old.state_dict())
    x = torch.randn(4, 3, 8, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a, b = old(x), new(y)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    weight = torch.randn_like(a)
    (a * weight).sum().backward()
    (b * weight).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(old.weight.grad, new.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        old.running_var.double(), new.running_var, atol=1e-7, rtol=1e-6
    )
    old.eval()
    new.eval()
    torch.testing.assert_close(old(x), new(x), atol=1e-6, rtol=1e-5)


def test_extreme_finite_curvature_forward_backward_and_eval():
    torch.manual_seed(19)
    x = torch.randn(2, 3, 8, 8)
    x[0, 0, 0, 0] = 2.805750132491818e20
    x.requires_grad_(True)
    bn = SurfaceInputBatchNorm(3)
    out = bn(x)
    assert torch.isfinite(out).all() and torch.isfinite(bn.running_var).all()
    assert bn.running_var.dtype == torch.float64 and bn.weight.dtype == torch.float32
    (out * torch.randn_like(out)).sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(bn.weight.grad).all()
    bn.eval()
    assert torch.isfinite(bn(x)).all()


def test_old_and_new_state_resume_and_checkpoint_recompute_buffers():
    old = torch.nn.BatchNorm2d(3)
    bn = SurfaceInputBatchNorm(3)
    assert bn.load_state_dict(old.state_dict()).missing_keys == []
    x = torch.ones(2, 3, 4, 4)
    x[0, 0, 0, 0] = 2.8e20
    bn(x)
    saved = {k: v.clone() for k, v in bn.state_dict().items()}
    with restore_native_buffers(bn):
        bn(x * 2)
    for k, v in bn.state_dict().items():
        torch.testing.assert_close(v, saved[k], rtol=0, atol=0)
    resumed = SurfaceInputBatchNorm(3)
    resumed.load_state_dict(saved)
    bn.eval()
    resumed.eval()
    torch.testing.assert_close(bn(x), resumed(x), rtol=0, atol=0)


def test_cumulative_momentum_matches_reference_and_no_running_stats():
    torch.manual_seed(20)
    for track in (True, False):
        bn = SurfaceInputBatchNorm(3, momentum=None, track_running_stats=track)
        reference = torch.nn.BatchNorm2d(
            3, momentum=None, track_running_stats=track
        ).double()
        for _ in range(3):
            x = torch.randn(2, 3, 4, 4)
            torch.testing.assert_close(
                bn(x), reference(x.double()).float(), rtol=0, atol=0
            )
