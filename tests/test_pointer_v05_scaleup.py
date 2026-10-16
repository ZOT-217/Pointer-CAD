"""Focused checks for the fixed ranking contract used by B4 scale-up."""
import pytest
import torch
from types import SimpleNamespace

from models.crs_pointercad.fixed_eval_v05 import fixed_slot_ranking
from scripts.train_pointer_v05_scaleup import fixed_examples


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
