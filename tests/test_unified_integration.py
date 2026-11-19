from copy import deepcopy
import json, math
from pathlib import Path
import pytest
import torch
from models.crs_pointercad.numeric_v2 import (
    NumericFeedbackConfig,
    ResidualNumericEncoder,
    NumericTargetConfig,
    source_role,
)
from models.crs_pointercad.sketch_v2 import same_loop_endpoint
from models.crs_pointercad.unified import validate_config


def test_n1_immediate_gradients_and_training_median_gain():
    torch.manual_seed(7)
    m = ResidualNumericEncoder(torch.ones(64), NumericFeedbackConfig(length_scale=0.05))
    m.calibrate([-0.2, 0, 0.1], ["length"] * 3)
    v = m([-0.2, 0, 0.1], ["length"] * 3)
    assert float(
        (v - m.anchor).norm(dim=-1).median() / m.anchor.norm()
    ) == pytest.approx(0.05)
    v.square().mean().backward()
    for p in m.parameters():
        assert (
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().sum() > 0
        )
    restored = ResidualNumericEncoder(torch.zeros(64))
    restored.load_state_dict(m.state_dict())
    torch.testing.assert_close(m([0.1], ["length"]), restored([0.1], ["length"]))


def test_t1_unclipped_separate_scales_and_explicit_uncalibrated_roles():
    c = NumericTargetConfig()
    x = torch.tensor([-3.0, 8.0, 0.4])
    roles = ["length", "angle", "direction"]
    torch.testing.assert_close(c.decode(c.encode(x, roles), roles), x)
    assert float(c.encode(torch.tensor([0.1]), ["length"])[0]) == 1.0
    assert NumericFeedbackConfig(length_scale=0.05).normalize(0.1, "length") == 2.0
    for role in ("knot", "integer", "weight"):
        with pytest.raises(ValueError, match="uncalibrated"):
            c.scales([role])
    override = NumericTargetConfig(
        role_scales=dict(c.role_scales, knot=10.0, integer=1.0, weight=1.0)
    )
    x = torch.tensor([731.76, -2.0, 2.3])
    roles = ["knot", "integer", "weight"]
    torch.testing.assert_close(override.decode(override.encode(x, roles), roles), x)


def test_closure_only_roundoff_not_executor_tolerance():
    a = (-0.004474110000000001, -0.021361794999999996)
    b = (-0.00447411, -0.021361795000000003)
    assert same_loop_endpoint(a, b)
    assert not same_loop_endpoint(a, (a[0] + 1e-12, a[1]))
    assert not same_loop_endpoint((0.0, 0.0), (1e-15, 0.0))


def test_primary_is_graph_enriched_and_unresolved_roles_fail():
    c = json.loads(Path("config/unified/primary.json").read_text())
    validate_config(c, ["length", "angle", "direction"])
    assert (
        c["pointer"]["no_repeat"]
        and c["pointer"]["gnn_candidate_context"]
        and c["pointer"]["gnn_feedback_mode"] == "graph_enriched"
    )
    with pytest.raises(ValueError, match="uncalibrated"):
        validate_config(c, ["knot"])
    bad = deepcopy(c)
    bad["pointer"]["full_candidate_bank"] = False
    with pytest.raises(ValueError):
        validate_config(bad)


def test_real_graph_feedback_changes_future_context_and_preserves_keys():
    from tests.test_pointer_v06_consumer import SMOKE_SELECTION
    from models.crs_pointercad.native_v06 import (
        CertifiedPointerV06Corpus,
        load_v06_selection,
    )
    from models.crs_pointercad.model import CRSExpandedPointerCAD
    from models.crs_pointercad.contracts import PointerType

    corpus = CertifiedPointerV06Corpus(
        load_v06_selection(SMOKE_SELECTION), split="train"
    )
    try:
        key = tuple(corpus.manifest["records"][1]["identity"])
        state, brep = corpus.state_for(key, 2)
        model = CRSExpandedPointerCAD(
            hidden_dim=16,
            use_native_brep=True,
            edge_owner_context=True,
            gnn_candidate_context=True,
            gnn_feedback_mode="graph_enriched",
        ).eval()
        maps = model._native_maps((state,), [brep])[0]
        for kind in (PointerType.EDGE, PointerType.FACE):
            bank = model.candidate_view(state, kind, native_maps=maps)
            keys = [e.external_key for e in bank]
            idx = next(i for i, e in enumerate(bank) if e.external_key in maps[3])
            g = model.feedback_for(kind, bank, idx)
            model.gnn_feedback_mode = "raw"
            raw = model.feedback_for(kind, bank, idx)
            model.gnn_feedback_mode = "graph_enriched"
            assert (g - raw).norm() > 0
            assert keys == [e.external_key for e in bank]
            model.zero_grad()
            g.square().sum().backward(retain_graph=True)
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.brep.graph_encoder.parameters()
            )
    finally:
        corpus.close()
