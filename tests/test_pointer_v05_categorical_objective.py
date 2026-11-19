"""Focused v0.5 Pointer ranking objective and legacy-loss regressions."""

import math
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from models.crs_pointercad import CRSExpandedPointerCAD
from models.crs_pointercad.native_v05 import CertifiedPointerV05Corpus
from models.crs_pointercad.heads import (
    ExpandedLoss,
    pointer_bce_per_slot,
    pointer_single_positive_ce_per_slot,
)
from models.crs_pointercad.training_v05 import (
    pointer_ranking_stats,
    training_action_loss_v05,
)
from tests.test_pointer_v05_consumer import CASES, collate, fixture_state
from scripts.train_pointer_v05_vlm import (
    CHAMFER_OUTLIER,
    certified_action_order,
    trainable_digest,
)


def test_single_positive_ce_uses_the_whole_valid_bank_and_restores_positive_gradient():
    scores = torch.zeros(456, requires_grad=True)
    positive = torch.zeros(456, dtype=torch.bool)
    positive[440] = True
    ce, slots = pointer_single_positive_ce_per_slot([scores], [positive])
    assert slots == 1
    torch.testing.assert_close(ce, torch.tensor(math.log(456)), rtol=1e-6, atol=1e-6)
    ce.backward()
    torch.testing.assert_close(
        scores.grad[440], torch.tensor(1 / 456 - 1), rtol=1e-6, atol=1e-6
    )
    bce, _ = pointer_bce_per_slot([torch.zeros(456)], [positive])
    torch.testing.assert_close(bce, torch.tensor(math.log(2)), rtol=1e-6, atol=1e-6)


def test_candidate_mask_excludes_padding_without_relabeling_target():
    scores = torch.tensor([0.0, 100.0, 1.0], requires_grad=True)
    positive = torch.tensor([False, False, True])
    valid = torch.tensor([True, False, True])
    loss, slots = pointer_single_positive_ce_per_slot([scores], [positive], [valid])
    assert slots == 1
    torch.testing.assert_close(
        loss, F.cross_entropy(scores[[0, 2]].unsqueeze(0), torch.tensor([1]))
    )
    loss.backward()
    assert scores.grad[1] == 0
    for wrong_positive, wrong_valid in (
        (torch.tensor([False, True, False]), valid),
        (torch.zeros(3, dtype=torch.bool), valid),
        (positive, torch.zeros(3, dtype=torch.bool)),
    ):
        with pytest.raises(ValueError):
            pointer_single_positive_ce_per_slot(
                [scores], [wrong_positive], [wrong_valid]
            )
    with pytest.raises(ValueError, match="align"):
        pointer_single_positive_ce_per_slot([scores], [])


def test_genuine_multi_positive_slot_keeps_bce_and_legacy_default_is_identical():
    scores = torch.tensor([1.1, -0.4, 0.7], requires_grad=True)
    positive = torch.tensor([True, False, True])
    mixed, count = pointer_single_positive_ce_per_slot([scores], [positive])
    old, old_count = pointer_bce_per_slot([scores], [positive])
    assert count == old_count == 1
    torch.testing.assert_close(mixed, old, rtol=0, atol=0)
    default = ExpandedLoss()
    _, metrics = default(pointer_logits=[scores], pointer_positive=[positive])
    torch.testing.assert_close(metrics["pointer"], old, rtol=0, atol=0)
    assert metrics["valid_pointer_slots"] == 1


def test_v05_action_uses_ce_and_reports_exact_rank_groups():
    torch.manual_seed(31)
    record = CASES["mirror-True"]
    sequence = collate(record)
    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=len(record["grammar_vocabulary"]),
        numeric_profile="v05",
        use_native_brep=False,
        vocab_size=256,
    ).eval()
    _, metrics, details = training_action_loss_v05(
        model, sequence, record, 0, fixture_state(record), None, return_details=True
    )
    expected = torch.stack(
        [
            F.cross_entropy(scores.unsqueeze(0), torch.tensor([t["target_index"]]))
            for scores, t in zip(details["pointer"], record["pointer_targets"])
        ]
    ).mean()
    torch.testing.assert_close(metrics["pointer"], expected)
    stats = metrics["pointer_stats"]
    assert stats["slots"] == len(record["pointer_targets"])
    assert stats["by_type"]["BODY"]["slots"] == stats["slots"]
    assert stats["by_bank_size"]["2-8"]["slots"] == stats["slots"]
    assert stats["reciprocal_rank_sum"] > 0
    assert stats["margin_slots"] == stats["slots"]
    assert len(details["feedback_vectors"]) == stats["slots"]
    assert len(details["pointer_hidden"]) == stats["slots"]
    assert details["first_candidate_embeddings"].shape[0] == len(
        details["candidate_keys"][0]
    )


def test_rank_stats_separate_large_list_and_bank_size():
    sources = [
        {
            "kind": "EDGE",
            "field": f"input_entities.edges[{slot}]",
            "target_index": index,
        }
        for slot, index in enumerate((2, 0, 1))
    ]
    scores = [
        torch.tensor([0.0, 1.0, 2.0]),
        torch.tensor([3.0, 2.0, 1.0]),
        torch.tensor([3.0, 2.0, 1.0]),
    ]
    stats = pointer_ranking_stats(scores, sources)
    assert stats["slots"] == 3 and stats["any_positive_at_1"] == 2
    assert stats["by_bank_size"]["2-8"]["slots"] == 3
    assert stats["by_list_size"]["2-8"]["slots"] == 3
    assert stats["reciprocal_rank_sum"] == pytest.approx(2.5)
    assert stats["margin_sum"] == pytest.approx(1.0)
    large = pointer_ranking_stats(
        [scores[0]] * 16,
        [
            {
                "kind": "EDGE",
                "field": f"input_entities.edges[{slot}]",
                "target_index": 2,
            }
            for slot in range(16)
        ],
    )
    assert large["by_large_list"][">=16"]["slots"] == 16
    assert large["by_list_size"]["9-32"]["slots"] == 16


def test_diagnostic_exclusion_removes_only_the_verified_chamfer_action():
    key, action = CHAMFER_OUTLIER
    edge_rows = [
        {"key": {"kind": "EDGE", "owner": "body", "local_index": i}} for i in range(456)
    ]
    chamfer = {
        "supervision": {
            "command": {
                "operations": ["SketchFeature"] * action + ["ChamferFeature"],
                "action_boundaries": [{"action_index": i} for i in range(action + 1)],
            },
            "pointer_targets": [
                {"action_index": action, "kind": "EDGE", "candidate_bank": 0}
            ]
            * 444,
            "candidate_banks": [{"candidates": edge_rows}],
        }
    }
    other_key = ("zero2cad100k-train", "sample-other", "000", "v000")
    other = {"supervision": {"command": {"action_boundaries": [{"action_index": 0}]}}}
    corpus = SimpleNamespace(
        records={key: SimpleNamespace(**chamfer), other_key: SimpleNamespace(**other)}
    )
    all_actions = certified_action_order(corpus)
    excluded = certified_action_order(corpus, True)
    assert len(all_actions) == len(excluded) + 1
    assert CHAMFER_OUTLIER in all_actions and CHAMFER_OUTLIER not in excluded
    assert set(all_actions) - set(excluded) == {CHAMFER_OUTLIER}
    layer = torch.nn.Linear(3, 2)
    layer.register_parameter(
        "scalar_temperature", torch.nn.Parameter(torch.tensor(1.0))
    )
    digest = trainable_digest(layer)
    assert trainable_digest(layer) == digest
    with torch.no_grad():
        layer.weight[0, 0] += 1
    assert trainable_digest(layer) != digest


def test_cached_verification_rejects_wrong_receipt_hash(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "native-v2-pointer-v05-release-v1",
                "representation": "pointer/0.2",
                "supervision": "0.5-causal-targets",
                "entries": [],
            }
        )
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt hash differs"):
        CertifiedPointerV05Corpus(
            release,
            corpus_root=tmp_path,
            anchors=tmp_path / "anchors.json",
            b3_source=tmp_path,
            verifier_python=tmp_path / "python",
            verification_output=tmp_path / "verification.json",
            verified_receipt=receipt,
            verified_receipt_sha256="0" * 64,
        )
