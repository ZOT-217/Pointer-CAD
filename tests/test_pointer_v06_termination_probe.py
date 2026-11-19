"""Small CPU checks for GT decision alignment and actual model-input truncation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.probe_pointer_v06_termination import causal_decision_input, score_decision
from scripts.check_pointer_v06_cache import configure_decoder_numerics


def fixture_sequence(*, wrong_shift=False):
    spans = [SimpleNamespace(start=2 + i, end=3 + i) for i in range(4)]
    target = SimpleNamespace(
        command_position=2, action_index=0, model_position=2 if wrong_shift else 3
    )
    pointer = SimpleNamespace(action_index=0, model_position=2, source_index=0)
    return SimpleNamespace(
        input_ids=torch.tensor([10, 11, 20, 21, 22, 23]),
        conditioning_end=2,
        action_boundaries=(SimpleNamespace(action_index=0, start=2, end=6),),
        token_spans=spans,
        grammar_positions=(target,),
        grammar_targets=torch.tensor([4]),
        pointer_positions=(pointer,),
        feedback_positions=(3,),
    )


def test_decision_input_excludes_gt_target_and_future_tokens():
    sequence = fixture_sequence()
    supervision = {"pointer_targets": [{"kind": "FACE", "target_index": 2}]}
    ids, mask, specs, index = causal_decision_input(
        sequence, supervision, 0, 2, torch.device("cpu")
    )
    assert ids.tolist() == [[10, 11, 20, 21]]
    assert mask.tolist() == [[1, 1, 1, 1]]
    assert index == 0
    assert len(specs) == 1 and specs[0]["feedback_position"] == 3
    assert specs[0]["target_index"] == 2


def test_decision_input_rejects_head_label_shift():
    with pytest.raises(ValueError, match="shift"):
        causal_decision_input(
            fixture_sequence(wrong_shift=True),
            {"pointer_targets": []},
            0,
            2,
            torch.device("cpu"),
        )


def test_scores_use_legal_candidates_and_multiple_exit_options():
    labels = ("<sx>", "<sl>", "<es>", "UNRELATED")
    decision = {
        "legal_candidates": ["<sx>", "<sl>", "<es>"],
        "gt_next_atom": "<sl>",
        "legal_exit_candidates": ["<sl>", "<es>"],
    }
    scored = score_decision(torch.tensor([3.0, 2.0, 1.0, 100.0]), labels, decision)
    assert scored["legal_top1"] == "<sx>" and scored["unmasked_top1"] == "UNRELATED"
    assert scored["gt_legal_rank"] == 2 and scored["best_exit_atom"] == "<sl>"
    assert scored["continue_minus_best_exit"] == 1.0


def test_manifest_has_distinct_gt_prefix_decisions_and_b3_exits():
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/pointer_v06_termination_learning_20261023/manifest.json"
    )
    manifest = json.loads(path.read_text())
    assert len(manifest["records"]) == 7
    assert sum(row["split"] == "fixed_e1" for row in manifest["records"]) == 6
    assert manifest["decision_count"] == 39
    assert {
        decision["gt_next_atom"]
        for row in manifest["records"]
        for decision in row["decisions"]
        if decision["decision_role"] == "gt_exit"
    } == {"<es>", "<sl>", "<sref>"}
    for row in manifest["records"]:
        by_loop = {}
        for decision in row["decisions"]:
            assert decision["gt_next_atom"] in decision["legal_candidates"]
            assert "<sx>" in decision["legal_candidates"]
            by_loop.setdefault(
                (decision["action_index"], decision["loop_path"]), []
            ).append(decision)
        for decisions in by_loop.values():
            assert {decision["decision_role"] for decision in decisions} == {
                "early_continue",
                "penultimate_continue",
                "gt_exit",
            }
            assert len({decision["command_position"] for decision in decisions}) == 3


def test_bf16_attention_modes_keep_checkpoint_precision():
    decoder = torch.nn.Module()
    decoder.register_parameter(
        "weight", torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16))
    )
    decoder.config = SimpleNamespace(_attn_implementation="flash_attention_2")
    decoder._attn_implementation = "flash_attention_2"
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([layer])
    model = SimpleNamespace(base_model=SimpleNamespace(model=decoder))
    configure_decoder_numerics(model, "bf16-flash_attention_2")
    configure_decoder_numerics(model, "bf16-eager")
    assert decoder.config._attn_implementation == "eager"
    assert decoder.weight.dtype == torch.bfloat16
