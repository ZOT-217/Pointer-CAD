"""CPU toy checkpoints exercise the existing trainer; no CAD/model inference."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.crs_pointercad.action_order import order_digest
from scripts import pointer_v05_continuation as state
from scripts import train_pointer_v05_scaleup as trainer


CONFIG = (
    Path(__file__).resolve().parents[1]
    / "config/pointer_v05_scaleup/pilot128_continuation.json"
)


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


def test_real_configuration_is_bounded_and_preserves_e1():
    config = state.load_config(CONFIG)
    assert (
        config["final_step"] - config["start_step"] == config["additional_steps"] == 311
    )
    assert config["evaluation_steps"] == [622, 722, 822, 933]
    assert config["bn_batch_stats"] is True
    assert (
        Path(config["output"]).parent == Path(config["parent_checkpoint"]).parent.parent
    )


@pytest.mark.parametrize(
    "key,value", [("lr", 0), ("final_step", 934), ("bn_batch_stats", False)]
)
def test_configuration_rejects_silent_contract_changes(tmp_path, key, value):
    config = json.loads(CONFIG.read_text())
    config[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="contract differs"):
        state.load_config(path)


def test_position_and_lr_guards_reject_reset_or_overshoot():
    config = state.load_config(CONFIG)
    order = list(range(2487))
    for epoch, cursor, step in (
        (2, 0, 622),
        (2, 800, 722),
        (2, 1600, 822),
        (2, 2487, 933),
    ):
        state.validate_position(epoch, cursor, step, order, config)
    for epoch, cursor, step in ((1, 0, 622), (2, 0, 0), (2, 8, 622), (2, 2487, 934)):
        with pytest.raises(ValueError):
            state.validate_position(epoch, cursor, step, order, config)
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=0)
    scheduler = state.constant_scheduler(optimizer, config, from_parent=True)
    state.validate_lr(optimizer, scheduler, 622, config)
    optimizer.param_groups[0]["lr"] = 0
    with pytest.raises(ValueError, match="positive LR"):
        state.validate_lr(optimizer, scheduler, 622, config)


class TinyModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.primary = torch.nn.Parameter(torch.tensor(1.0))
        self.rare = torch.nn.Parameter(torch.tensor(2.0))
        self.register_buffer("tracked", torch.tensor([7.0]))
        self.base_model = SimpleNamespace(
            model=SimpleNamespace(gradient_checkpointing_enable=lambda **kw: None)
        )

    def to(self, device):
        assert str(device) == "cuda"  # Keep every test tensor on CPU.
        return self

    def encode_visual(self, *args):
        return torch.zeros(1)


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    sources = (
        state.TRAINER,
        "scripts/pointer_v05_scaleup_common.py",
        "scripts/train_provisional_v2_vlm.py",
        "scripts/train_pointer_v05_vlm.py",
        "scripts/pointer_v05_continuation.py",
        "config/pointer_v05_scaleup_acp.sh",
    )
    for name in sources:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("toy source " + name)
    index_path = root / "index.json"
    index_path.write_text("{}")
    parent_dir = tmp_path / "pilot128"
    parent_dir.mkdir()
    output = tmp_path / "pilot128-continuation-lr2p5e-5"
    parent = parent_dir / "step-00000622.pt"
    original_log = parent_dir / "metrics.jsonl"
    original_log.write_text("preserve original metrics\n")
    train_key, val_key = ("train", "000", "000", "v000"), ("val", "000", "000", "v000")
    order = [(train_key, i) for i in range(2487)]
    val_examples = [(val_key, 0)]
    config = {
        **state.CONTRACT,
        "parent_checkpoint": str(parent),
        "output": str(output),
        "parent_trainer_sha256": "a" * 64,
        "parent_order_sha256": order_digest(order),
        "validation_actions_sha256": order_digest(val_examples),
    }
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=622)
    for i in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = model.primary.square() + (model.rare.square() if i < 2 else 0)
        loss.backward()
        optimizer.step()
        scheduler.step()
    optimizer.param_groups[0]["lr"] = 0.0
    scheduler.load_state_dict(
        {
            **scheduler.state_dict(),
            "last_epoch": 622,
            "_step_count": 623,
            "_last_lr": [0.0],
        }
    )
    metadata = {
        "checkpoint_format": trainer.CHECKPOINT,
        "representation": "pointer/0.2",
        "supervision": "0.5-causal-targets",
        "pointer_objective": "single_positive_ce",
        "index_sha256": trainer.sha(index_path),
        "stage": "pilot128",
        "seed": trainer.SEED,
        "lr": 1e-4,
        "epochs": 2,
        "max_steps": 622,
        "accumulation": 8,
        "world_size": 1,
        "validation_actions_sha256": order_digest(val_examples),
        "trainable_shapes": {n: list(p.shape) for n, p in model.named_parameters()},
        "trainable_dtypes": {n: str(p.dtype) for n, p in model.named_parameters()},
        "grammar_classes": ["G"],
        "base_revision": trainer.legacy.BASE_REVISION,
        "base_shards": {},
        "source_sha256": {n: trainer.sha(root / n) for n in sources[:4]},
    }
    metadata["source_sha256"][state.TRAINER] = config["parent_trainer_sha256"]
    config["parent_metadata_sha256"] = state.digest(metadata)
    trainer.legacy.checkpoint(
        parent, model, optimizer, scheduler, metadata, 1, len(order), 622, order, 0, 1
    )
    config_path = root / "config/pilot128_continuation.json"
    config_path.write_text(json.dumps(config))
    records = {
        key: SimpleNamespace(
            supervision={
                "grammar_vocabulary": ["G"],
                "command": {
                    "action_boundaries": [
                        {"action_index": i}
                        for i in range(2487 if key == train_key else 1)
                    ]
                },
            }
        )
        for key in (train_key, val_key)
    }

    class Corpus:
        def __init__(self, *args, read_only=False):
            assert read_only  # No receipt copying in a continuation.
            self.records = records

        def collate_record(self, *args):
            return SimpleNamespace(pixel_values=None, image_grid_thw=None)

        def state_for(self, *args):
            return None, None

        def close(self):
            pass

    evaluation_calls = []
    controls = {"steps": 0, "stop_at": None, "fail_final_validation": False}

    def loss(model, sequence, supervision, action, *args, **kwargs):
        return model.primary.square() + (
            model.rare.square() if action % 3 == 0 else 0
        ), {}

    def gradients(model):
        controls["steps"] += 1
        if controls["steps"] == controls["stop_at"]:
            trainer.legacy._STOP = True
        return {}

    def evaluate(model, corpus, collator, examples, **kwargs):
        assert kwargs["bn_batch_stats"] is True
        # The trainer writes the checkpoint before requesting each E1.
        latest = max(int(p.stem.split("-")[1]) for p in output.glob("step-*.pt"))
        split = "validation" if examples == val_examples else "train"
        evaluation_calls.append((latest, split))
        if (
            controls["fail_final_validation"]
            and latest == 933
            and split == "validation"
        ):
            raise RuntimeError("simulated preemption during final E1")
        return {
            "model_mode": "eval_uvnet_bn_batch_stats",
            "mean_action_loss": float(model.primary.detach()),
            "groups": {
                "ordinary_unique_EDGE": {
                    "strict_top1": 0,
                    "slots": 1,
                    "mean_margin": -1,
                }
            },
        }

    patches = {
        "ROOT": root,
        "INDEX": index_path,
        "MODEL": root / "base",
        "validate_index": lambda: {},
        "stage_records": lambda *args: {train_key},
        "ShardedCorpus": Corpus,
        "CRSExpandedPointerCAD": TinyModel,
        "Stage2QwenCollator": lambda *args, **kw: None,
        "AutoProcessor": SimpleNamespace(from_pretrained=lambda *args, **kw: None),
        "fixed_examples": lambda corpus, keys: [(key, 0) for key in sorted(keys)],
        "training_action_loss": loss,
        "gradient_report": gradients,
        "evaluate": evaluate,
        "gpu_utilization": lambda: {},
    }
    for name, value in patches.items():
        monkeypatch.setattr(trainer, name, value)
    monkeypatch.setattr(trainer.legacy, "BASE_SHARDS", {})
    monkeypatch.setattr(trainer.legacy, "_STOP", False)
    monkeypatch.setattr(
        trainer,
        "validate_index",
        lambda: {"records": [{"identity": val_key, "phase": "heldout"}]},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: "CPU test double"
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(trainer.signal, "signal", lambda *args: None)

    def run(resume=None):
        args = [
            "trainer",
            "--stage",
            "pilot128",
            "--mode",
            "train",
            "--output",
            str(output),
            "--epochs",
            "3",
            "--max-steps",
            "933",
            "--lr",
            "2.5e-5",
            "--continuation-config",
            str(config_path),
        ]
        if resume:
            args.extend(["--resume", str(resume)])
        monkeypatch.setattr(trainer.sys, "argv", args)
        trainer.main()

    return SimpleNamespace(
        run=run,
        config=config,
        root=root,
        parent=parent,
        metadata=metadata,
        output=output,
        controls=controls,
        evaluation_calls=evaluation_calls,
        original_log=original_log,
        order=order,
    )


def test_parent_identity_checks_remain_strict(toy_run):
    run = toy_run
    saved = torch.load(run.parent, weights_only=False, mmap=True)
    runtime = {
        **run.metadata,
        "lr": 2.5e-5,
        "epochs": 3,
        "max_steps": 933,
        "source_sha256": {**run.metadata["source_sha256"], state.TRAINER: "b" * 64},
    }
    state.validate_parent(saved, runtime, run.config, order_digest(run.order))
    wrong_source = copy.deepcopy(runtime)
    wrong_source["source_sha256"]["scripts/train_pointer_v05_vlm.py"] = "c" * 64
    with pytest.raises(ValueError, match="compatibility mismatch"):
        state.validate_parent(saved, wrong_source, run.config, order_digest(run.order))
    saved["metadata"]["pointer_objective"] = "wrong"
    with pytest.raises(ValueError, match="metadata identity mismatch"):
        state.validate_parent(saved, runtime, run.config, order_digest(run.order))


def test_actual_loop_restores_moments_resumes_and_finishes_pending_final_e1(toy_run):
    run = toy_run
    original = run.parent.read_bytes()
    parent = torch.load(run.parent, weights_only=False, mmap=True)
    run.controls["stop_at"] = 2
    run.run()
    converted = torch.load(run.output / "step-00000622.pt", weights_only=False)
    assert_exact(converted["model"], parent["model"])
    assert_exact(converted["optimizer"]["state"], parent["optimizer"]["state"])
    assert converted["optimizer"]["param_groups"][0]["lr"] == 2.5e-5
    assert (converted["epoch"], converted["cursor"], converted["global_step"]) == (
        2,
        0,
        622,
    )
    assert converted["metadata"]["continuation"]["configuration"] == run.config
    assert [x[0] for x in run.evaluation_calls] == [622, 622]
    trainer.legacy._STOP = False
    run.controls["fail_final_validation"] = True
    with pytest.raises(RuntimeError, match="simulated preemption"):
        run.run(run.output / "step-00000624.pt")
    assert run.controls["steps"] == 311
    final_path = run.output / "step-00000933.pt"
    final_bytes = final_path.read_bytes()
    final = torch.load(final_path, weights_only=False)
    assert (final["epoch"], final["cursor"], final["global_step"]) == (2, 2487, 933)
    assert final["scheduler"]["last_epoch"] == 311
    assert (
        final["optimizer"]["state"][0]["step"]
        == parent["optimizer"]["state"][0]["step"] + 311
    )
    assert (
        final["optimizer"]["state"][1]["step"] > parent["optimizer"]["state"][1]["step"]
    )
    assert not state.evaluation_path(run.output, 933).exists()
    run.controls["fail_final_validation"] = False
    run.run(final_path)
    assert run.controls["steps"] == 311  # No post-budget optimizer step.
    for step in (622, 722, 822, 933):
        assert state.read_evaluation(run.output, step, final["metadata"]) is not None
    calls = len(run.evaluation_calls)
    run.run(final_path)
    assert len(run.evaluation_calls) == calls  # Completed E1 is reused.
    assert run.controls["steps"] == 311
    assert final_path.read_bytes() == final_bytes
    assert run.parent.read_bytes() == original
    assert run.original_log.read_text() == "preserve original metrics\n"
    # A direct call without --resume also cannot overwrite an existing continuation.
    with pytest.raises(ValueError, match="already exist"):
        run.run()
    # A changed implementation cannot pass continuation checkpoint identity checks.
    (run.root / "scripts/pointer_v05_continuation.py").write_text("changed source")
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        run.run(final_path)
