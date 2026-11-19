"""Exercise the actual B4 ACP shell with a fake Python, never a GPU."""

import json
import os
from pathlib import Path
import subprocess

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "config/pointer_v05_scaleup_acp.sh"


def _fixture(tmp_path):
    root = tmp_path / "repo"
    config = root / "config" / "pointer_v05_scaleup"
    config.mkdir(parents=True)
    for name in ("index.json", "microfit.json"):
        (config / name).write_text("{}")
    output = tmp_path / "experiment"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['B4_TEST_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    fake_python.chmod(0o755)
    source = LAUNCHER.read_text()
    python_assignment = "PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python"
    output_assignment = (
        "OUTPUT_ROOT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016"
    )
    assert python_assignment in source and output_assignment in source
    script = root / "config" / LAUNCHER.name
    script.write_text(
        source.replace(python_assignment, f"PYTHON_BIN={fake_python}").replace(
            output_assignment, f"OUTPUT_ROOT={output}"
        )
    )
    return script, output, tmp_path / "calls.jsonl"


def _launch(script, calls, stage, **extra_env):
    env = {**os.environ, "B4_TEST_CALLS": str(calls), **extra_env}
    return subprocess.run(
        ["bash", str(script), stage],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )


def _calls(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def _trainer_calls(path):
    return [
        args for args in _calls(path) if "scripts/train_pointer_v05_scaleup.py" in args
    ]


def test_fixed_stage_command_starts_fresh_then_uses_latest_published_checkpoint(
    tmp_path,
):
    script, output, calls = _fixture(tmp_path)
    first = _launch(script, calls, "pilot128")
    assert first.returncode == 0, first.stderr
    assert len(_trainer_calls(calls)) == 1
    assert "--resume" not in _trainer_calls(calls)[0]

    stage = output / "pilot128"
    metrics = stage / "metrics.jsonl"
    metrics.write_text("existing metrics\n")
    for name in ("step-00000020.pt", "step-00000346.pt"):
        (stage / name).write_bytes(b"published checkpoint")
    (stage / "step-00000347.pt").touch()
    (stage / "step-00000600.tmp").touch()
    second = _launch(
        script, calls, "pilot128", B4_CHECKPOINT=str(stage / "step-00000020.pt")
    )
    assert second.returncode == 0, second.stderr
    resumed = _trainer_calls(calls)[-1]
    assert resumed[resumed.index("--resume") + 1] == str(stage / "step-00000346.pt")
    assert metrics.read_text() == "existing metrics\n"


@pytest.mark.parametrize(
    ("stage", "last_step"),
    [
        ("microfit", 320),
        ("pilot128", 622),
        ("train512", 2628),
    ],
)
def test_completed_stage_exits_zero_without_loading_training_python(
    tmp_path, stage, last_step
):
    script, output, calls = _fixture(tmp_path)
    stage_root = output / stage
    stage_root.mkdir(parents=True)
    metrics = stage_root / "metrics.jsonl"
    metrics.write_text("existing metrics\n")
    (stage_root / f"step-{last_step:08d}.pt").write_bytes(b"published checkpoint")
    result = _launch(script, calls, stage)
    assert result.returncode == 0, result.stderr
    assert "complete" in result.stdout.lower()
    assert _calls(calls) == []
    assert metrics.read_text() == "existing metrics\n"


def test_existing_metrics_without_checkpoint_are_preserved_and_require_recovery(
    tmp_path,
):
    script, output, calls = _fixture(tmp_path)
    stage = output / "pilot128"
    stage.mkdir(parents=True)
    metrics = stage / "metrics.jsonl"
    metrics.write_text("existing metrics\n")
    result = _launch(script, calls, "pilot128")
    assert result.returncode != 0
    assert (
        "no complete checkpoint" in result.stderr.lower()
        or "no complete checkpoint" in result.stdout.lower()
    )
    assert _calls(calls) == []
    assert metrics.read_text() == "existing metrics\n"


def test_continuation_command_resumes_its_own_latest_and_recovers_final_evaluation(
    tmp_path,
):
    script, output, calls = _fixture(tmp_path)
    original = output / "pilot128"
    original.mkdir(parents=True)
    (original / "metrics.jsonl").write_text("original metrics\n")
    (original / "step-00000622.pt").write_bytes(b"original checkpoint")
    first = _launch(script, calls, "pilot128-continue")
    assert first.returncode == 0, first.stderr
    args = _trainer_calls(calls)[-1]
    stage = output / "pilot128-continuation-lr2p5e-5"
    for option, expected in (
        ("--output", str(stage)),
        ("--epochs", "3"),
        ("--max-steps", "933"),
        ("--accumulation", "8"),
        ("--lr", "2.5e-5"),
    ):
        assert args[args.index(option) + 1] == expected
    assert "--continuation-config" in args and "--resume" not in args
    for step in (622, 722, 933):
        (stage / f"step-{step:08d}.pt").write_bytes(b"continuation checkpoint")
        result = _launch(script, calls, "pilot128-continue")
        assert result.returncode == 0, result.stderr
        args = _trainer_calls(calls)[-1]
        # Even at 933 the trainer must verify identity and finish any missing E1;
        # it checks the budget before taking any optimizer step.
        assert args[args.index("--resume") + 1] == str(stage / f"step-{step:08d}.pt")
    assert (original / "metrics.jsonl").read_text() == "original metrics\n"
    assert (original / "step-00000622.pt").read_bytes() == b"original checkpoint"
