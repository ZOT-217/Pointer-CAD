"""Targeted CPU checks for the single-sample prefix divergence diagnostic."""

from __future__ import annotations

import pytest

from scripts.probe_pointer_v06_prefix_divergence import (
    DEFAULT_GT_PROBE,
    DEFAULT_MANIFEST,
    DEFAULT_TRACES,
    add_comparisons,
    first_difference,
    inspect_inputs,
)


def test_first_difference_preserves_atom_type_and_position():
    gt = ["<ss>", "SELF_FRAME", "<frame>", "<pt>", "0.0"]
    descriptors = [
        {"category": "grammar", "field": "reference_plane", "json_path": "$.plane"}
    ] * 4
    descriptors.append(
        {"category": "numeric", "field": "transform", "json_path": "$.origin.x"}
    )
    assert first_difference(gt, ["<ss>", "XY"], descriptors) == {
        "atom_index_zero_based": 1,
        "atom_number_one_based": 2,
        "gt": "SELF_FRAME",
        "predicted": "XY",
        "type": "grammar",
        "field": "reference_plane",
        "json_path": "$.plane",
    }
    assert first_difference(gt, ["1.5"], descriptors, start=4)["type"] == "numeric"


@pytest.mark.skipif(
    not all(
        path.exists() for path in (DEFAULT_MANIFEST, DEFAULT_GT_PROBE, *DEFAULT_TRACES)
    ),
    reason="saved single-sample diagnostic artifacts are unavailable",
)
def test_offline_real_sample_has_three_pretermination_seeds():
    plan = inspect_inputs(DEFAULT_MANIFEST, DEFAULT_TRACES, DEFAULT_GT_PROBE)
    assert [item["prefix_atoms"] for item in plan["seeds"]] == [33, 43, 53]
    assert plan["terminal_control"]["prefix_atoms"] == 63
    assert all(
        row["first_divergence"]["atom_index_zero_based"] == 1
        for row in plan["prior_free_traces"]
    )


def test_generated_margin_matching_marks_only_seed_prefix_identical():
    def branch(seed, count, margin, *, score_only=False):
        return {
            "seed": {"after_curve": seed},
            "score_only": score_only,
            "curve_list_decisions": [
                {
                    "after_curve": count,
                    "generated_atom_index": 0,
                    "margin": margin,
                    "prediction": "<sx>",
                    "same_gt_loop": True,
                }
            ],
        }

    branches = [
        branch(1, 1, 10),
        branch(2, 2, 5),
        branch(3, 3, 1),
        branch(4, 4, -8, score_only=True),
    ]
    branches[0]["curve_list_decisions"].append(
        {
            "after_curve": 4,
            "generated_atom_index": 31,
            "margin": 9,
            "prediction": "<sx>",
            "same_gt_loop": True,
        }
    )
    anchors, matched = add_comparisons({}, branches)
    assert anchors[4]["margin"] == -8
    drifted = next(row for row in matched if row["branch_after_curve"] == 4)
    assert drifted["prefix_identical"] is False
    assert drifted["branch_minus_gt_margin"] == 17
    branches[0]["curve_list_decisions"][-1]["same_gt_loop"] = False
    _, only_same_loop = add_comparisons({}, branches)
    assert not any(row["branch_after_curve"] == 4 for row in only_same_loop)
