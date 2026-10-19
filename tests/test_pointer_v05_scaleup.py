"""Focused checks for B4 fixed ranking and BN evaluation."""
import pytest
import torch
import numpy as np
from types import SimpleNamespace

from models.crs_pointercad.fixed_eval_v05 import fixed_slot_ranking
from models.crs_pointercad.model import CRSExpandedPointerCAD
from scripts.train_pointer_v05_scaleup import fixed_examples, uvnet_bn_batch_stats


def test_tied_positive_is_inclusive_but_not_strict():
    result = fixed_slot_ranking(torch.tensor([2.0, 2.0, -1.0]), 1)
    assert result["strict_top1"] == 0
    assert result["inclusive_top1"] == 1
    assert result["tie_aware_mrr"] == pytest.approx(0.75)
    assert (result["rank_min"], result["rank_max"]) == (1, 2)


def test_unique_positive_margin_and_invalid_scores():
    result = fixed_slot_ranking(torch.tensor([-1.0, 3.0, 1.0]), 1)
    assert result["strict_top1"] == result["inclusive_top1"] == 1
    assert result["margin"] == 2.0
    with pytest.raises(ValueError):
        fixed_slot_ranking(torch.tensor([0.0, float("nan")]), 0)


def test_fixed_evaluation_includes_edge_and_nonedge_action():
    key = ("zero2cad100k-train", "sample-test", "000", "v000")
    supervision = {"command": {"operations": ["Sketch", "ChamferFeature", "ExtrudeFeature"],
                               "action_boundaries": [{"action_index": i} for i in range(3)]},
                   "pointer_targets": [{"action_index": 0, "kind": "FACE"},
                                       {"action_index": 1, "kind": "EDGE"},
                                       {"action_index": 1, "kind": "EDGE"},
                                       {"action_index": 2, "kind": "BODY"},
                                       {"action_index": 2, "kind": "PROFILE"}]}
    corpus = SimpleNamespace(records={key: SimpleNamespace(supervision=supervision)})
    assert fixed_examples(corpus, {key}) == [(key, 1), (key, 0)]


def test_single_loose_edge_uses_batch_stats_without_changing_bn_buffers():
    import dgl

    model = CRSExpandedPointerCAD(hidden_dim=16, pointer_dim=8, use_native_brep=True)
    model.eval()
    model.brep.forward = lambda graph: ((torch.zeros(1, 8),), (torch.zeros(2, 8),), None, None)
    state = SimpleNamespace(native_face_embeddings={}, native_edge_embeddings={},
                            native_body_face_embeddings={})
    prepared = SimpleNamespace(graph=dgl.graph(([0, 1], [1, 0]), num_nodes=2),
                               face_keys=("face-0", "face-1"), edge_keys=("edge-0",),
                               loose_edge_keys=("loose-0",),
                               loose_edge_features=np.zeros((1, 18, 12), dtype=np.float32))
    before = {name: value.clone() for name, value in model.brep.named_buffers()}

    with torch.no_grad(), uvnet_bn_batch_stats(model, True):
        assert not model.training
        assert all(not module.training for module in model.modules()
                   if not isinstance(module, (torch.nn.BatchNorm1d,
                                              torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)))
        native = model._native_maps((state,), [prepared])[0]

    assert native[1]["loose-0"].shape == (8,)
    assert torch.isfinite(native[1]["loose-0"]).all()
    assert all(torch.equal(value, before[name]) for name, value in model.brep.named_buffers())
