"""CPU checks for the fixed-prefix content/serialization controls."""

from __future__ import annotations

import json

import pytest
import torch

from scripts.probe_pointer_v06_numeric_serialization import (
    DEFAULT_BASELINE_TRACE,
    SCALAR_POSITIONS,
    _build_conditions,
    _tokenize_conditions,
)
from tests.test_pointer_v06_inference import _tiny_predictor


def _fixtures(tmp_path):
    gt = ["ATOM"] * 64
    gt[0:3] = ["<sx>", "<line>", "<lv>"]
    gt[4], gt[6], gt[8], gt[10] = "<lv>", "<lv>", "<lv>", "<sx>"
    gt[56], gt[58], gt[60], gt[62], gt[63] = "-0.04", "0.04", "-0.04", "-0.04", "<es>"
    plan = {"gt_action_atoms": gt}
    generated = [
        "<sx>",
        "<line>",
        "<lv>",
        "-0.024644171819090843",
        "<lv>",
        "0.0048008132725954056",
        "<lv>",
        "-0.029746668413281441",
        "<lv>",
        "-0.027281943708658218",
        "<sx>",
    ]
    trace = tmp_path / "baseline.json"
    trace.write_text(
        json.dumps(
            {
                "seed": {"after_curve": 3, "prefix_atoms": 53},
                "qwen_cache": "off",
                "decoder_numerics": "bf16-flash_attention_2",
                "generated_atoms": generated,
            }
        )
    )
    return plan, trace


def test_conditions_only_change_four_scalars_and_short_long_pairs_round_trip(tmp_path):
    plan, trace = _fixtures(tmp_path)
    rows = _build_conditions(plan, trace)
    assert [row["condition"] for row in rows] == ["A", "B", "C", "D"]
    assert all(len(row["prefix_atoms"]) == 63 for row in rows)
    for row in rows:
        assert [row["prefix_atoms"][position] for position in SCALAR_POSITIONS] == row[
            "scalar_texts"
        ]
    for position in range(63):
        if position not in SCALAR_POSITIONS:
            assert len({row["prefix_atoms"][position] for row in rows}) == 1
    for short, long in ((rows[0], rows[1]), (rows[2], rows[3])):
        assert short["scalar_values"] == long["scalar_values"]
        assert [float(item) for item in short["scalar_texts"]] == long["scalar_values"]
        assert [float(item) for item in long["scalar_texts"]] == short["scalar_values"]


def test_tokenizer_observes_distinct_short_and_long_strings():
    class Tokenizer:
        @staticmethod
        def convert_ids_to_tokens(ids):
            return [chr(token) for token in ids]

    class Collator:
        tokenizer = Tokenizer()

        @staticmethod
        def _encode_atom(atom):
            return [ord(char) for char in atom]

    rows = _tokenize_conditions(
        [
            {
                "condition": "A",
                "name": "gt-short",
                "scalar_texts": ["0.04"] * 4,
                "scalar_values": [0.04] * 4,
                "prefix_atoms": ["<lv>", "0.04"],
            },
            {
                "condition": "B",
                "name": "gt-long",
                "scalar_texts": ["0.040000000000000001"] * 4,
                "scalar_values": [0.04] * 4,
                "prefix_atoms": ["<lv>", "0.040000000000000001"],
            },
            {
                "condition": "C",
                "name": "pred-short",
                "scalar_texts": ["0.004800813272595406"] * 4,
                "scalar_values": [0.004800813272595406] * 4,
                "prefix_atoms": ["<lv>", "0.004800813272595406"],
            },
            {
                "condition": "D",
                "name": "pred-long",
                "scalar_texts": ["0.0048008132725954056"] * 4,
                "scalar_values": [0.004800813272595406] * 4,
                "prefix_atoms": ["<lv>", "0.0048008132725954056"],
            },
        ],
        Collator(),
    )
    assert (
        rows[0]["scalar_subtokens"][0]["subtoken_ids"]
        != rows[1]["scalar_subtokens"][0]["subtoken_ids"]
    )
    assert rows[0]["scalar_subtokens"][0]["same_float"] is True
    assert rows[1]["scalar_subtokens"][0]["same_float"] is True


@pytest.mark.skipif(
    not DEFAULT_BASELINE_TRACE.is_file(), reason="saved sample-20329 trace unavailable"
)
def test_saved_20329_predicted_scalars_use_default_training_serialization():
    trace = json.loads(DEFAULT_BASELINE_TRACE.read_text())
    predictor, model = _tiny_predictor()
    assert predictor.numeric_feedback_format == "raw"
    for text in [trace["generated_atoms"][index] for index in (3, 5, 7, 9)]:
        with torch.no_grad():
            model.numeric_heads.scalar.bias.fill_(float(text))
        expected = repr(float(model.numeric_heads.scalar.bias.item()))
        assert expected == repr(float(text))
        start = len(predictor._all_ids())
        assert predictor.numeric_atom("LENGTH") == expected
        assert predictor._all_ids()[start:] == predictor.collator._encode_atom(expected)
        assert predictor.decisions[-1]["numeric_feedback_format"] == "raw"
