"""Bounded CPU checks for the existing Train512 split and real trainer control flow."""

import json
import os
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

import pytest
import torch

from scripts import pointer_v05_continuation as reports
from scripts import train_pointer_v05_scaleup as trainer
from scripts.pointer_v05_scaleup_common import INDEX, load, stage_records


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/pointer_v05_scaleup/train512_owner_scale.json"
LAUNCHER = ROOT / "config/pointer_v05_train512_owner_scale_acp.sh"
TRAIN2K_CONFIG = ROOT / "config/pointer_v05_scaleup/train2k_owner_scale.json"
TRAIN2K_LAUNCHER = ROOT / "config/pointer_v05_train2k_owner_state_context.sh"


def test_existing_selection_availability_and_actual_budget():
    config, index = load(CONFIG), load(INDEX)
    train, pilot = stage_records(index, "train512"), stage_records(index, "pilot128")
    validation = {
        tuple(r["identity"]) for r in index["records"] if r["phase"] == "heldout"
    }
    assert len(train) == config["distinct_train_records"] == 512
    assert len(pilot) == config["retained_pilot128_records"] == 128
    assert len(validation) == 128 and pilot <= train and not train & validation
    assert len({key[:2] for key in train | validation}) == 640
    assert all(key[0] == "zero2cad100k-train" for key in train | validation)
    selection = {
        tuple(r["identity"]): r
        for r in load(ROOT / "config/pointer_v05_scaleup/selection.json")["records"]
    }
    assert train == {key for key, row in selection.items() if row["split"] == "train"}
    assert all(selection[key]["phase"] in {"pilot128", "train512"} for key in train)
    images = {
        tuple(r["corpus_identity"]): r
        for r in load(ROOT / "config/stage2_expanded9k_zero2cad_arrow_index.json")[
            "entries"
        ]
    }
    # Existing B4 internal train/validation pool, not the upstream official test benchmark.
    assert all(
        images[key]["source"] == "upstream_original"
        and images[key]["upstream_split"] == "test"
        for key in train | validation
    )
    by_identity = {tuple(r["identity"]): r for r in index["records"]}
    actions = sum(by_identity[key]["actions"] for key in train)
    targets = sum(by_identity[key]["target_counts"]["pointer_targets"] for key in train)
    assert actions == config["actions_per_epoch"] == 10506
    assert targets == config["pointer_targets_per_epoch"] == 19966
    assert config["epochs"] == 2 and config["accumulation"] == 8
    assert config["max_steps"] == 2 * ((actions + 7) // 8) == 2628
    assert config["seed"] == trainer.SEED == 20261016 and config["lr"] == 1e-4
    assert config["owner_state_context"] is True and config["eval_steps"] == [622]
    assert (
        config["fixed_train_phase"] == "pilot128"
        and config["fixed_validation_phase"] == "heldout"
    )
    assert Path(config["output"]).name == "train512-owner-state-context"
    # Only small published manifests and file existence; no Native pack/overlay hashing or encoding.
    for number, shard in enumerate(index["shards"]):
        release = Path(shard["release"])
        assert Path(shard["anchors"]).is_file()
        entries = {
            tuple(e["identity"]): e for e in load(release / "manifest.json")["entries"]
        }
        for key, row in by_identity.items():
            if row["shard"] == number:
                entry = entries[key]
                assert entry["actions"] == row["actions"]
                assert dict(entry["target_counts"]) == row["target_counts"]
                assert (release / entry["artifact"]).is_file()


def assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_exact(a, b)
    else:
        assert left == right


@pytest.fixture
def toy_scale(tmp_path, monkeypatch):
    keys = [("train", str(i), "000", "v000") for i in range(3)]
    val_key = ("val", "0", "000", "v000")
    index = {
        "records": [
            {"identity": key, "phase": phase, "split": split}
            for key, phase, split in [
                (keys[0], "pilot128", "train"),
                (keys[1], "pilot128", "train"),
                (keys[2], "train512", "train"),
                (val_key, "heldout", "validation"),
            ]
        ]
    }
    records = {
        key: SimpleNamespace(
            supervision={
                "grammar_vocabulary": ["G"],
                "pointer_targets": [{}] * count,
                "command": {
                    "action_boundaries": [{"action_index": i} for i in range(count)]
                },
            }
        )
        for key, count in zip([*keys, val_key], [5, 4, 2, 1])
    }
    controls = {
        "updates": 0,
        "actions": [],
        "evaluations": [],
        "fail": None,
        "stop_at": None,
    }
    output = tmp_path / "train512-owner-state-context"

    class Corpus:
        def __init__(self, index, required, output, **kwargs):
            expected = (
                {val_key}
                if controls.get("stage") == "train2k"
                else set(keys) | {val_key}
            )
            assert required == expected
            self.records = records

        def collate_record(self, *args):
            return SimpleNamespace(pixel_values=None, image_grid_thw=None)

        def state_for(self, *args):
            return None, None

        def close(self):
            pass

    class Train2KCorpus:
        def __init__(self, selection):
            assert {tuple(row["identity"]) for row in selection["records"]} == set(
                keys[:2]
            )
            self.records = {key: records[key] for key in keys[:2]}

        def collate_record(self, *args):
            return SimpleNamespace(pixel_values=None, image_grid_thw=None)

        def state_for(self, *args):
            return None, None

        def close(self):
            pass

    class Model(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["edge_owner_context"] is True
            assert kwargs["pointer_dim"] == 128 and kwargs["numeric_profile"] == "v05"
            self.primary = torch.nn.Parameter(torch.tensor(1.0))
            self.edge_owner_context = torch.nn.Linear(128, 128, bias=False)
            torch.nn.init.zeros_(self.edge_owner_context.weight)
            self.register_buffer("tracked", torch.tensor([7.0]))
            self.base_model = SimpleNamespace(
                model=SimpleNamespace(gradient_checkpointing_enable=lambda **kw: None)
            )

        def to(self, device):
            assert str(device) == "cuda"  # Deliberate CPU test double; no CUDA tensors.
            return self

        def encode_visual(self, *args):
            return torch.zeros(1)

    def loss(model, sequence, supervision, action, *args, **kwargs):
        controls["actions"].append((id(supervision), action))
        noise = random.random() + torch.rand(())
        return (
            model.primary + model.edge_owner_context.weight[0, 0] + noise
        ).square(), {}

    def gradients(model):
        controls["updates"] += 1
        if controls["updates"] == controls["stop_at"]:
            trainer.legacy._STOP = True
        return {}

    def examples(corpus, selected):
        assert selected in (
            set(keys[:2]),
            {val_key},
        )  # Original fixed E1 subsets, never all Train512.
        return [(key, 0) for key in sorted(selected)]

    def evaluate(model, corpus, collator, selected, **kwargs):
        assert kwargs["bn_batch_stats"] is True
        step = max(int(p.stem.split("-")[1]) for p in output.glob("step-*.pt"))
        split = "validation" if selected == [(val_key, 0)] else "train"
        controls["evaluations"].append((step, split))
        with trainer.preserve_rng():
            random.random()
            torch.rand(1)
            if controls["fail"] == (step, split):
                raise RuntimeError("simulated preemption during E1")
        return {
            "model_mode": "eval_uvnet_bn_batch_stats",
            "mean_action_loss": 1.0,
            "groups": {},
        }

    patches = {
        "validate_index": lambda: index,
        "ShardedCorpus": Corpus,
        "CRSExpandedPointerCAD": Model,
        "Stage2QwenCollator": lambda *a, **kw: None,
        "AutoProcessor": SimpleNamespace(from_pretrained=lambda *a, **kw: None),
        "fixed_examples": examples,
        "training_action_loss": loss,
        "gradient_report": gradients,
        "evaluate": evaluate,
        "gpu_utilization": lambda: {},
    }
    for name, value in patches.items():
        monkeypatch.setattr(trainer, name, value)
    monkeypatch.setattr(trainer.train2k_data, "Train2KCorpus", Train2KCorpus)
    monkeypatch.setattr(
        trainer.train2k_data, "validate_selection", lambda selection, **kw: selection
    )
    monkeypatch.setattr(trainer.legacy, "BASE_SHARDS", {})
    monkeypatch.setattr(trainer.legacy, "_STOP", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: "CPU test double"
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(trainer.signal, "signal", lambda *args: None)

    def run(resume=None, destination=None, max_steps=4, stage="train512"):
        nonlocal output
        if destination:
            output = destination
        controls["stage"] = stage
        args = [
            "trainer",
            "--stage",
            stage,
            "--mode",
            "train",
            "--owner-state-context",
            "--output",
            str(output),
            "--epochs",
            "2",
            "--max-steps",
            str(max_steps),
            "--accumulation",
            "8",
            "--checkpoint-every",
            "50",
            "--eval-every",
            "200",
            "--eval-steps",
            "1",
        ]
        if stage == "train2k":
            from scripts.pointer_v05_train2k_data import SELECTION_SCHEMA

            selection_path = output / "train2k-selection.json"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            sample_records = [
                {
                    "sample_key": str(i),
                    "identity": list(key),
                    "actions": count,
                    "pointer_targets": count,
                    "physical_source": {
                        "dataset": "ADSKAILab/Zero-To-CAD-100k",
                        "uuid": str(i),
                        "kind": "arrow-row",
                        "split": "train",
                    },
                }
                for i, (key, count) in enumerate(zip(keys[:2], (5, 4)))
            ]
            selection_path.write_text(
                json.dumps(
                    {
                        "schema": SELECTION_SCHEMA,
                        "records": sample_records,
                        "fit_record_identities": [list(key) for key in keys[:2]],
                        "actions_per_epoch": 9,
                        "pointer_targets_per_epoch": 9,
                        "training_image_protocol": "blender-eight-view-rgb-4",
                    }
                )
            )
            args.extend(["--train2k-selection", str(selection_path)])
        if resume:
            args.extend(["--resume", str(resume)])
        monkeypatch.setattr(trainer.sys, "argv", args)
        trainer.main()

    return SimpleNamespace(run=run, output=output, controls=controls)


def test_actual_loop_fresh_exact_resume_pending_e1_and_completed_rerun(
    toy_scale, tmp_path
):
    run = toy_scale
    run.controls["fail"] = (1, "validation")
    with pytest.raises(RuntimeError, match="simulated preemption"):
        run.run()
    initial = torch.load(run.output / "step-00000000.pt", weights_only=False)
    assert initial["optimizer"]["state"] == {} and initial["global_step"] == 0
    assert torch.count_nonzero(initial["model"]["edge_owner_context.weight"]) == 0
    assert initial["metadata"]["pointer_objective"] == "single_positive_ce"
    assert initial["metadata"]["owner_state_context"]["added_parameters"] == 16384
    assert initial["scheduler"]["T_max"] == 4
    assert initial["metadata"]["train512_budget"]["fixed_train_records"] == 2
    assert initial["metadata"]["train512_budget"]["optimizer_updates_per_epoch"] == 2
    assert not reports.evaluation_path(run.output, 1).exists()
    run.controls.update(fail=None, stop_at=2)
    run.run(run.output / "step-00000001.pt")
    assert run.controls["evaluations"][-4:] == [
        (1, "train"),
        (1, "validation"),
        (2, "train"),
        (2, "validation"),
    ]
    trainer.legacy._STOP = False
    run.controls.update(fail=(4, "validation"), stop_at=None)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        run.run(run.output / "step-00000002.pt")
    final_path = run.output / "step-00000004.pt"
    final_bytes = final_path.read_bytes()
    final = torch.load(final_path, weights_only=False)
    assert (final["epoch"], final["cursor"], final["global_step"]) == (1, 11, 4)
    assert (
        final["scheduler"]["last_epoch"] == 4
        and final["optimizer"]["param_groups"][0]["lr"] == 0
    )
    assert run.controls["updates"] == 4 and len(run.controls["actions"]) == 22
    run.controls["fail"] = None
    run.run(final_path)
    assert (
        reports.read_evaluation(run.output, 4, final["metadata"])["stage"] == "train512"
    )
    calls = len(run.controls["evaluations"])
    run.run(final_path)
    assert len(run.controls["evaluations"]) == calls and run.controls["updates"] == 4
    assert final_path.read_bytes() == final_bytes
    with pytest.raises(ValueError, match="already exist"):
        run.run()
    # An uninterrupted fresh run must reach identical state, including optimizer, RNG and cursor.
    run.run(destination=tmp_path / "uninterrupted")
    uninterrupted = torch.load(
        tmp_path / "uninterrupted/step-00000004.pt", weights_only=False
    )
    for field in (
        "model",
        "optimizer",
        "scheduler",
        "rng_by_rank",
        "epoch",
        "cursor",
        "global_step",
        "consumed_hash",
    ):
        assert_exact(final[field], uninterrupted[field])
    startup = json.loads(
        (tmp_path / "uninterrupted/metrics.jsonl").read_text().splitlines()[0]
    )
    assert startup["checkpoint_resume"] is None and startup["fresh_trainable_sha256"]


def test_budget_and_trained_pilot_checkpoint_cannot_silently_change_run(toy_scale):
    run = toy_scale
    with pytest.raises(ValueError, match="complete epochs"):
        run.run(max_steps=5)
    run.run()
    saved = torch.load(run.output / "step-00000000.pt", weights_only=False)
    saved["metadata"]["stage"] = "pilot128"
    path = run.output / "wrong-pilot.pt"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        run.run(path)


def test_train2k_uses_sample_corpus_and_fixed_e1_reader_with_exact_resume(toy_scale):
    run = toy_scale
    run.controls["stop_at"] = 1
    run.run(stage="train2k")
    first = torch.load(run.output / "step-00000001.pt", weights_only=False)
    assert first["global_step"] == 1 and first["epoch"] == 0 and first["cursor"] == 8
    assert first["scheduler"]["T_max"] == 4
    assert first["metadata"]["stage"] == "train2k"
    assert first["metadata"]["train2k_budget"]["distinct_records"] == 2
    assert first["metadata"]["train2k_budget"]["optimizer_updates_per_epoch"] == 2
    assert first["metadata"]["world_size"] == 1

    trainer.legacy._STOP = False
    run.controls["stop_at"] = None
    run.run(resume=run.output / "step-00000001.pt", stage="train2k")
    final_path = run.output / "step-00000004.pt"
    final = torch.load(final_path, weights_only=False)
    assert final["global_step"] == 4 and final["scheduler"]["last_epoch"] == 4
    report = json.loads((run.output / "fixed-eval-step-00000004.json").read_text())
    assert report["global_step"] == 4 and report["stage"] == "train2k"
    assert run.controls["updates"] == 4
    before = len(run.controls["evaluations"])
    run.run(resume=final_path, stage="train2k")
    assert run.controls["updates"] == 4 and len(run.controls["evaluations"]) == before


def test_same_launcher_fresh_latest_final_logs_and_failure_exit(tmp_path):
    repo, output = tmp_path / "repo", tmp_path / "output"
    config = load(CONFIG)
    config["output"] = str(output)
    config_path = repo / CONFIG.relative_to(ROOT)
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(config))
    spy = tmp_path / "python-spy"
    spy.write_text(
        "#!/root/miniconda/envs/PointerCAD/bin/python\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1] == '-': os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "if sys.argv[1] == '-c': print('CPU CUDA-check double'); sys.exit(0)\n"
        "Path(os.environ['ARGUMENTS']).write_text(json.dumps(sys.argv[1:]))\n"
        "print('trainer double complete', flush=True)\nsys.exit(int(os.environ.get('EXIT_CODE', '0')))\n"
    )
    spy.chmod(0o755)
    script = repo / LAUNCHER.relative_to(ROOT)
    script.write_text(
        LAUNCHER.read_text()
        .replace(
            "PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python", f"PYTHON_BIN={spy}"
        )
        .replace(load(CONFIG)["output"], str(output))
    )
    args_file = tmp_path / "arguments.json"

    def launch(code=0):
        result = subprocess.run(
            ["bash", str(script)],
            capture_output=True,
            text=True,
            env={**os.environ, "ARGUMENTS": str(args_file), "EXIT_CODE": str(code)},
        )
        return result, json.loads(args_file.read_text()) if args_file.exists() else []

    result, args = launch()
    assert (
        result.returncode == 0 and "--resume" not in args and "--checkpoint" not in args
    )
    assert (
        args[args.index("--max-steps") + 1] == "2628"
        and "--owner-state-context" in args
    )
    assert args[args.index("--eval-steps") + 1] == "622"
    (output / "metrics.jsonl").write_text("preserve\n")
    assert launch()[0].returncode != 0  # Refuse a metrics-only restart.
    for name in ("step-00000000.pt", "step-00000622.pt", "step-00009999.tmp"):
        (output / name).write_text("checkpoint fixture")
    (output / "step-00002628.pt").touch()  # Ignore empty and symlinked checkpoints.
    (output / "step-00002627.pt").symlink_to(output / "step-00000622.pt")
    result, args = launch()
    assert result.returncode == 0 and args[args.index("--resume") + 1].endswith(
        "step-00000622.pt"
    )
    (output / "step-00002628.pt").write_text("complete checkpoint fixture")
    result, args = launch(7)
    assert result.returncode == 7 and args[args.index("--resume") + 1].endswith(
        "step-00002628.pt"
    )
    assert (output / "metrics.jsonl").read_text() == "preserve\n"
    logs = list((output / "logs").glob("*/console.log"))
    assert len(logs) == 4 and all("UTC start:" in p.read_text() for p in logs)
    assert "trainer double complete" in logs[-1].read_text() or any(
        "trainer double complete" in p.read_text() for p in logs
    )


def test_train2k_launcher_derives_budget_resumes_and_skips_completed_run(tmp_path):
    repo, output = tmp_path / "repo", tmp_path / "output"
    config = load(TRAIN2K_CONFIG)
    config["output"] = str(output)
    config_path = repo / TRAIN2K_CONFIG.relative_to(ROOT)
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(config))
    output.mkdir()
    (output / "train2k-selection.json").write_text(
        json.dumps(
            {
                "distinct_train_records": 2048,
                "actions_per_epoch": 42024,
                "optimizer_updates_total": 10506,
                "epochs": 2,
                "accumulation": 8,
            }
        )
    )
    (output / "step-00000100.pt").write_bytes(b"interrupted checkpoint")

    spy = tmp_path / "python-spy"
    spy.write_text(
        "#!/root/miniconda/envs/PointerCAD/bin/python\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1] == '-': os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "if sys.argv[1] == '-c': print('CPU CUDA-check double'); sys.exit(0)\n"
        "if sys.argv[1:3] == ['-u', 'scripts/train_pointer_v05_scaleup.py']:\n"
        " args = sys.argv[1:]\n"
        " out = Path(args[args.index('--output') + 1])\n"
        " step = int(args[args.index('--max-steps') + 1])\n"
        " mode = os.environ['TRAINER_MODE']\n"
        " if mode == 'partial':\n"
        "  (out / 'step-00000400.pt').write_bytes(b'partial checkpoint')\n"
        "  (out / 'metrics.jsonl').write_text(json.dumps({'phase': 'startup'}) + '\\n')\n"
        " elif mode == 'complete':\n"
        "  (out / f'step-{step:08d}.pt').write_bytes(b'complete checkpoint')\n"
        "  with (out / 'metrics.jsonl').open('a') as stream:\n"
        "   stream.write(json.dumps({'phase': 'complete', 'global_step': step}) + '\\n')\n"
        "  (out / f'fixed-eval-step-{step:08d}.json').write_text(json.dumps({'global_step': step}))\n"
        " with Path(os.environ['SEEN']).open('a') as stream: stream.write(json.dumps(args) + '\\n')\n"
        " print('trainer double complete', flush=True); sys.exit(0)\n"
        "sys.exit(0)\n"
    )
    spy.chmod(0o755)
    script = repo / TRAIN2K_LAUNCHER.relative_to(ROOT)
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        TRAIN2K_LAUNCHER.read_text()
        .replace(
            "PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python", f"PYTHON_BIN={spy}"
        )
        .replace(load(TRAIN2K_CONFIG)["output"], str(output))
    )
    seen = tmp_path / "trainer-arguments.jsonl"

    def launch(mode):
        return subprocess.run(
            ["bash", str(script)],
            capture_output=True,
            text=True,
            env={**os.environ, "SEEN": str(seen), "TRAINER_MODE": mode},
        )

    first = launch("partial")
    assert first.returncode == 0
    first_args = json.loads(seen.read_text().splitlines()[0])
    assert first_args[first_args.index("--resume") + 1].endswith("step-00000100.pt")
    assert first_args[first_args.index("--max-steps") + 1] == "10506"
    assert first_args[first_args.index("--eval-steps") + 1] == "2628"
    assert "--owner-state-context" in first_args and "--checkpoint" not in first_args

    second = launch("complete")
    assert second.returncode == 0
    second_args = json.loads(seen.read_text().splitlines()[1])
    assert second_args[second_args.index("--resume") + 1].endswith("step-00000400.pt")
    final = output / "fixed-eval-step-00010506.json"
    assert json.loads(final.read_text())["global_step"] == 10506

    third = launch("partial")
    assert third.returncode == 0 and "already complete at step 10506" in third.stdout
    assert len(seen.read_text().splitlines()) == 2
