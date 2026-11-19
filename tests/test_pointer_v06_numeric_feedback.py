"""CPU entry-point regressions; all model/GPU/CAD execution is mocked."""

from __future__ import annotations

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from models.crs_pointercad import inference_v06, sequence
from scripts import benchmark_pointer_v06_freegen as benchmark
from scripts import probe_pointer_v06_numeric_feedback as probe


@pytest.fixture
def runner(monkeypatch, tmp_path):
    seed = {"prefix_atoms": 53, "after_curve": 3}
    suffix = [
        "<sx>",
        "<line>",
        "<lv>",
        "-0.04",
        "<lv>",
        "0.04",
        "<lv>",
        "0.04",
        "<lv>",
        "-0.04",
        "<es>",
    ]
    plan = {
        "sample_id": "sample-20329",
        "images": [f"view-{i}" for i in range(8)],
        "seeds": [seed],
        "gt_action_atoms": ["<ss>"] * 53 + suffix,
        "gt_descriptors": [{"category": "grammar"} for _ in range(64)],
    }
    for position in (56, 58, 60, 62):
        plan["gt_descriptors"][position] = {"category": "numeric"}

    raw_trace = tmp_path / "raw-trace.json"
    raw_trace.write_text(
        json.dumps(
            {
                "seed": seed,
                "qwen_cache": "off",
                "decoder_numerics": "bf16-flash_attention_2",
                "generated_atoms": suffix[:-1] + ["<sx>"],
            }
        )
    )
    reference = tmp_path / "reference.json"
    reference.write_text(
        json.dumps(
            {
                "global_step": 10966,
                "sample_id": "sample-20329",
                "numerics": "bf16-flash_attention_2",
                "qwen_cache": "off",
                "results": [
                    {
                        "mode": "baseline",
                        "source_trace": str(raw_trace),
                        "generated_atoms": 11,
                        "termination": "max_new_atoms",
                        "closed_sketch": False,
                        "committed": False,
                        "wall_seconds": 0.5,
                    }
                ],
            }
        )
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe_pointer_v06_numeric_feedback.py",
            "--reference-summary",
            str(reference),
            "--output-dir",
            str(output),
            "--device",
            "cuda:0",
        ],
    )
    monkeypatch.setattr(probe, "inspect_inputs", lambda *_: plan)

    decoder = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
    decoder.config = SimpleNamespace(
        _attn_implementation="flash_attention_2", max_position_embeddings=32768
    )
    model = SimpleNamespace(
        base_model=SimpleNamespace(model=decoder), eval=lambda: None
    )
    loads, device_selections, branches, image_calls = [], [], [], []

    def load(checkpoint, device):
        loads.append((checkpoint, device))
        return model, ["<sx>", "<es>"], object(), 10966, {"model_load_seconds": 0.0}

    class Collator:
        tokenizer = SimpleNamespace()

        def __init__(self, *_args, **_kwargs):
            pass

        @staticmethod
        def _encode_atom(atom):
            return list(atom.encode())

    monkeypatch.setattr(torch.cuda, "set_device", device_selections.append)
    monkeypatch.setattr(benchmark, "_load", load)
    monkeypatch.setattr(benchmark, "_gpu_metadata", lambda _: {"gpu_name": "mock"})
    monkeypatch.setattr(benchmark, "_sample_alarm", lambda _: nullcontext())
    monkeypatch.setattr(sequence, "Stage2QwenCollator", Collator)
    monkeypatch.setattr(
        probe.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout="mock-head\n")
    )

    def configure(successful_mode):
        def branch(_model, _processor, _labels, actual_plan, actual_seed, args):
            assert actual_plan is plan and actual_seed == seed
            assert args.max_new_atoms == 0
            assert args.max_qwen_tokens == decoder.config.max_position_embeddings
            assert args.branch_timeout_seconds == 900
            mode = args.numeric_feedback_format
            branches.append(mode)
            success = mode == successful_mode
            atoms = suffix[:-1] + (["<es>"] if success else ["<sx>"])
            return {
                "seed": seed,
                "generated_atoms": atoms,
                "curve_list_decisions": [
                    {
                        "after_curve": 4,
                        "action_atom_position": 63,
                        "generated_atom_index": 10,
                        "prediction": atoms[-1],
                        "margin": -1.0 if success else 1.0,
                        "legal_logits": [{"atom": "<es>", "rank": 1 if success else 2}],
                    }
                ],
                "termination": "closed_and_committed" if success else "timeout",
                "failure": None
                if success
                else {"stage": "timeout", "code": "sample_wall_time"},
                "commit_attempted": success,
                "committed": success,
                "generated_qwen_subtokens": 30,
                "wall_seconds": 0.25,
            }

        def predictor(_model, _processor, _labels, **kwargs):
            assert kwargs["max_qwen_tokens"] == 32768
            assert kwargs["use_cache"] is False
            assert kwargs["numeric_feedback_format"] == successful_mode
            return object()

        def image_to_cad(images, image_dir, **kwargs):
            assert images == plan["images"]
            assert kwargs["max_actions"] == 1 and kwargs["max_atoms_per_action"] == 0
            assert kwargs["grammar_runtime"] == "reference"
            image_calls.append(image_dir)
            (image_dir / "generation-trace.json").write_text(
                json.dumps(
                    {
                        "actions": [
                            {
                                "atoms": plan["gt_action_atoms"],
                                "committed": True,
                                "commit_attempted": True,
                                "feature_type": "Sketch",
                            }
                        ],
                        "failure": {"stage": "decoder", "code": "max_actions"},
                        "termination_reason": "max_actions",
                    }
                )
            )
            return SimpleNamespace(failure={"stage": "decoder", "code": "max_actions"})

        monkeypatch.setattr(probe, "run_branch", branch)
        monkeypatch.setattr(inference_v06, "ModelPredictorV06", predictor)
        monkeypatch.setattr(inference_v06, "image_to_cad", image_to_cad)

    return SimpleNamespace(
        output=output,
        loads=loads,
        devices=device_selections,
        branches=branches,
        images=image_calls,
        configure=configure,
    )


@pytest.mark.parametrize("successful_mode", ["sig6", "fixed3", None])
def test_main_writes_all_outputs_and_runs_only_required_branches(
    runner, capsys, successful_mode
):
    runner.configure(successful_mode)
    # A pre-load NameError leaves this empty directory; rerunning must be safe.
    runner.output.mkdir()
    probe.main()

    assert runner.branches == (
        ["sig6"] if successful_mode == "sig6" else ["sig6", "fixed3"]
    )
    assert len(runner.loads) == len(runner.devices) == 1
    assert len(runner.images) == (successful_mode is not None)
    summary = json.loads((runner.output / "summary.json").read_text())
    rows = [
        json.loads(line)
        for line in (runner.output / "results.jsonl").read_text().splitlines()
    ]
    assert rows == summary["results"]
    assert rows[0]["feedback_mode"] == "raw"
    assert summary["selected_image_to_cad_mode"] == successful_mode
    assert summary["per_action_atom_limit"] == 0
    assert summary["max_qwen_tokens"] == 32768
    assert (runner.output / "offline-inspection.json").is_file()
    assert "Curve-4 margin/top-1" in (runner.output / "report.md").read_text()
    for mode in runner.branches:
        trace = json.loads((runner.output / f"trace-gt-prefix-{mode}.json").read_text())
        diagnostic = trace["curve_list_decisions"][0]
        assert diagnostic["gt_atom_at_decision"] == "<es>"
        assert diagnostic["semantically_comparable_to_gt_exit"] is True
    if successful_mode:
        assert rows[-1]["request"] == "image_to_cad_empty_state_first_action"
        assert rows[-1]["commit_success"] is True
    else:
        assert len(rows) == 3
        assert all(row["termination_class"] == "time_censored" for row in rows[1:])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert printed[-1]["summary"] == str(runner.output / "summary.json")


def test_main_rejects_nonempty_output_before_model_loading(runner):
    runner.configure(None)
    runner.output.mkdir()
    artifact = runner.output / "existing-trace.json"
    artifact.write_text("existing experiment artifact\n")
    with pytest.raises(FileExistsError, match="refusing to overwrite nonempty"):
        probe.main()
    assert artifact.read_text() == "existing experiment artifact\n"
    assert runner.loads == runner.devices == runner.branches == runner.images == []
