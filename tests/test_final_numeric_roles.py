import pytest
import torch
from models.crs_pointercad.numeric_v2 import NumericTargetConfig


def cfg():
    return NumericTargetConfig(
        "T1",
        dict(
            length=0.1,
            angle=3.141592653589793,
            direction=1.0,
            scalar=1.0,
            integer=1.0,
            weight=1.0,
            knot=10.0,
        ),
        dict(knot="asinh", weight="log"),
    )


def test_causal_domain_roundtrip_and_positive_weights():
    # Fixed global transform: no per-curve extrema or future GT argument.
    x = torch.tensor(
        [-900.0, -7.0, 0.0, 1.0, 700.0, 0.02, 1.0, 4.0], dtype=torch.float64
    )
    roles = ["knot"] * 5 + ["weight"] * 3
    c = cfg()
    y = c.decode(c.encode(x, roles), roles)
    assert torch.allclose(y.double(), x, rtol=2e-6, atol=1e-6)
    assert (c.decode(torch.tensor([-20.0, 0.0, 20.0]), ["weight"] * 3) > 0).all()
    with pytest.raises(ValueError):
        c.encode(torch.tensor([0.0]), ["weight"])


def test_large_knot_loss_gradient_reduced_without_changing_lengths():
    x = torch.tensor([500.0, 0.02])
    roles = ["knot", "length"]
    c = cfg()
    linear = NumericTargetConfig("T1", c.role_scales)
    p = torch.zeros(2, requires_grad=True)
    g = torch.autograd.grad((p - c.encode(x, roles)).square().sum(), p)[0]
    q = torch.zeros(2, requires_grad=True)
    old = torch.autograd.grad((q - linear.encode(x, roles)).square().sum(), q)[0]
    assert abs(g[0]) < abs(old[0]) / 5
    assert g[1] == old[1]
