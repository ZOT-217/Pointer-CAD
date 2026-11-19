"""Missing dependencies must stop before costly snapshot reads or torchrun."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts import check_provisional_v2_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


def test_missing_ijson_fails_before_heavy_imports(monkeypatch):
    monkeypatch.setattr(
        runtime.importlib.util,
        "find_spec",
        lambda name: None if name == "ijson" else object(),
    )

    def unexpected_import(name):
        pytest.fail(f"Loaded {name} before checking all required dependencies")

    monkeypatch.setattr(runtime.importlib, "import_module", unexpected_import)
    with pytest.raises(
        RuntimeError, match="Missing runtime dependencies: ijson"
    ) as error:
        runtime.check_dependencies()
    assert "--no-deps -r" in str(error.value)


def test_broken_compiled_dependency_is_not_accepted(monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: object())

    def broken_import(name):
        if name == "flash_attn":
            raise ImportError("undefined CUDA symbol")
        return object()

    monkeypatch.setattr(runtime.importlib, "import_module", broken_import)
    with pytest.raises(ImportError, match="undefined CUDA symbol"):
        runtime.check_dependencies()


def test_missing_or_empty_model_shard_fails_without_hashing(tmp_path):
    for name in runtime.MODEL_FILES:
        (tmp_path / name).write_text('{"model_type": "qwen2_5_vl"}')
    shard = tmp_path / "model-00002-of-00002.safetensors"
    shard.write_bytes(b"")
    with pytest.raises(RuntimeError, match="model-00002-of-00002.safetensors"):
        runtime.check_model_files(tmp_path)
    shard.unlink()
    with pytest.raises(RuntimeError, match="model-00002-of-00002.safetensors"):
        runtime.check_model_files(tmp_path)


def fake_python(tmp_path, fail_runtime=False, training_exit=0):
    path = tmp_path / "python"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print('stdout:' + sys.argv[1], flush=True)\n"
        "print('stderr:' + sys.argv[1], file=sys.stderr, flush=True)\n"
        + (
            "sys.exit(23 if 'check_provisional_v2_runtime.py' in sys.argv[1] else 0)\n"
            if fail_runtime
            else f"sys.exit({training_exit} if sys.argv[1] == '-m' else 0)\n"
        )
    )
    path.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON_BIN": str(path),
        "CALL_LOG": str(tmp_path / "calls.jsonl"),
        "OUTPUT": str(tmp_path / "output"),
        "MODEL": str(tmp_path / "model"),
    }
    (tmp_path / "model").mkdir()
    for shard in (
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ):
        (tmp_path / "model" / shard).touch()
    return env


def test_wrapper_stops_before_snapshot_gate_and_distributed_launch(tmp_path):
    env = fake_python(tmp_path, fail_runtime=True)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/acp/run_provisional_v2_vlm.sh"), "A"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 23
    calls = [
        json.loads(line) for line in Path(env["CALL_LOG"]).read_text().splitlines()
    ]
    assert len(calls) == 1
    assert calls[0][0].endswith("check_provisional_v2_runtime.py")
    output = Path(env["OUTPUT"])
    assert not (output / "run_data.json").exists()
    log = next((output / "logs").glob("launch-*/console.log")).read_text()
    assert "stdout:" in log and "stderr:" in log
    assert "check_provisional_v2_runtime.py" in log


def test_wrapper_uses_same_interpreter_and_preserves_two_gpu_action_budget(tmp_path):
    env = fake_python(tmp_path)
    # A different torchrun on PATH or from a legacy override must not select
    # a different Python environment from the one that passed preflight.
    env["TORCHRUN_BIN"] = "/does/not/exist/torchrun"
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/acp/run_provisional_v2_vlm.sh"), "A"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    calls = [
        json.loads(line) for line in Path(env["CALL_LOG"]).read_text().splitlines()
    ]
    assert len(calls) == 4
    assert calls[0][0].endswith("check_provisional_v2_runtime.py")
    assert calls[1][0].endswith("check_provisional_v2_launch.py")
    assert calls[2][0].endswith("check_provisional_v2_encoder_coverage.py")
    assert calls[3][:4] == [
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
    ]
    for option, value in (
        ("--accumulation", "2"),
        ("--max-actions", "16"),
        ("--max-steps", "2"),
    ):
        assert calls[3][calls[3].index(option) + 1] == value
    assert calls[3][calls[3].index("--redirects") + 1] == "3"
    assert calls[3][calls[3].index("--tee") + 1] == "3"
    log_dir = Path(calls[3][calls[3].index("--log-dir") + 1])
    assert log_dir.parent.parent == Path(env["OUTPUT"]) / "logs"


def test_training_failure_keeps_exit_code_and_persistent_console(tmp_path):
    env = fake_python(tmp_path, training_exit=17)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/acp/run_provisional_v2_vlm.sh"), "A"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 17
    logs = list((Path(env["OUTPUT"]) / "logs").glob("launch-*/console.log"))
    assert len(logs) == 1
    original = logs[0].read_text()
    assert "stdout:-m" in original and "stderr:-m" in original
    assert "Console log:" in original
    # Retrying in the same output directory must retain the previous attempt.
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/acp/run_provisional_v2_vlm.sh"), "A"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 17
    assert len(list((Path(env["OUTPUT"]) / "logs").glob("launch-*/console.log"))) == 2
    assert logs[0].read_text() == original


def test_wrapper_refuses_to_mix_training_metrics_from_an_earlier_attempt(tmp_path):
    env = fake_python(tmp_path)
    output = Path(env["OUTPUT"])
    output.mkdir()
    (output / "metrics.jsonl").write_text('{"global_step":1}\n')
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/acp/run_provisional_v2_vlm.sh"), "A"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "fresh AFS directory" in result.stdout + result.stderr
    assert not Path(env["CALL_LOG"]).exists()
    assert (output / "metrics.jsonl").read_text() == '{"global_step":1}\n'
