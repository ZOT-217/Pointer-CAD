"""Scope: checkpoint modality, point wrapper construction, and legacy resume records."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cadquery_baseline import model
from cadquery_baseline.conditioning import image_point
from cadquery_baseline.inference import generate


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 4)
        self.config = SimpleNamespace(
            image_token_id=12,
            video_token_id=13,
            vision_start_token_id=14,
            vision_end_token_id=15,
            text_config=SimpleNamespace(vocab_size=16, hidden_size=4),
        )
        self.model = SimpleNamespace(
            visual=nn.Identity(),
            language_model=SimpleNamespace(
                gradient_checkpointing_enable=lambda **kwargs: None,
                gradient_checkpointing_disable=lambda: None,
            ),
        )

    def get_input_embeddings(self):
        return self.embedding


@pytest.mark.parametrize("with_point", [False, True])
def test_generator_rebuilds_the_training_adapter_once(
    tmp_path, monkeypatch, with_point
):
    monkeypatch.setattr(
        model.backbone, "load_qwen35", lambda *a, **kw: TinyQwen().requires_grad_(False)
    )
    monkeypatch.setattr(
        model.backbone,
        "inject_lora",
        lambda qwen, **kw: qwen.embedding.requires_grad_(),
    )
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda value: 1,
        encode=lambda *a, **kw: [1],
    )
    monkeypatch.setattr(
        model.backbone, "load_processor", lambda _: SimpleNamespace(tokenizer=tokenizer)
    )
    monkeypatch.setattr(image_point, "FrozenUtonia", lambda **kw: nn.Linear(3, 3))
    config = {
        "model": "stub",
        "updates": 1,
        "max_length": 32,
        "lora_rank": 1,
        "lora_alpha": 1,
        "seed": 0,
    }
    if with_point:
        weights = tmp_path / "utonia.stub"
        weights.write_bytes(b"stub")
        config["pointcloud"] = {
            "enabled": True,
            "kind": "surface",
            "min_tokens": 1,
            "frame": "CAD_WORLD_M",
            "center": False,
            "scale": 1.0,
            "reduction": "deterministic_fps_voronoi",
            "encoder_package": "point-transformer-v3==0.1.2",
            "accounting_token_id": 0,
            "tokens": 2,
            "grid_size_m": 0.001,
            "feature_dim": 3,
            "weights": str(weights),
            "weights_sha256": hashlib.sha256(b"stub").hexdigest(),
        }
    trained = model.build(config, "cpu")
    saved = {
        "format": image_point.FORMAT if with_point else model.FORMAT,
        "step": 1,
        "config": config,
        "index_sha256": {},
        "model": {
            name: torch.full_like(value, 0.125)
            for name, value in trained.named_parameters()
            if value.requires_grad
        },
    }
    generator = generate.Generator(tmp_path / "step.pt", saved, device="cpu")
    assert isinstance(generator.model, image_point.ImagePointModel) == with_point
    if with_point:
        assert isinstance(generator.model.qwen, TinyQwen)
    for name, expected in saved["model"].items():
        assert torch.equal(generator.model.state_dict()[name], expected)


def test_resume_preserves_committed_point_generation(tmp_path, monkeypatch):
    checkpoint = tmp_path / "step.pt"
    torch.save({"config": {"pointcloud": {"enabled": True}}}, checkpoint)
    index = tmp_path / "index.jsonl"
    index.write_text("")
    weights = tmp_path / "utonia.pth"
    output = tmp_path / "old_run"
    output.mkdir()
    key = ["fixture", "part", "000-v000"]
    inputs = {
        "source": key[0],
        "record_key": key[1],
        "variant_id": key[2],
        "assets": {"rgb": [], "pointcloud_surface": {"path": "surface.npz"}},
    }
    full = {**inputs, "assets": {**inputs["assets"], "cadquery": {"path": "gt.py"}}}
    program = output / "000000.py"
    program.write_text("retained\n")
    generation = {
        "key": key,
        "program_path": str(program),
        "status": "generated",
        "completed": True,
        "generated_tokens": 4,
        "seconds": 1,
        "stop_reason": "eos",
    }
    (output / "inputs.jsonl").write_text(json.dumps(inputs) + "\n")
    (output / "selected_keys.json").write_text(json.dumps([key]))
    (output / "generations.jsonl").write_text(json.dumps(generation) + "\n")
    (output / "run.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "index": str(index),
                "max_new_tokens": 2048,
                "seconds_per_program": 120,
                "selected_records": 1,
                "generator_options": {"point_weights": str(weights)},
            }
        )
    )

    def unexpected_build(*args, **kwargs):
        pytest.fail("A completed resume must not build a model")

    monkeypatch.setattr(generate, "build", unexpected_build)
    assert (
        generate.run(
            [full], output, checkpoint, index=index, point_weights=weights, resume=True
        )
        == 0
    )
    assert program.read_text() == "retained\n"
    assert json.loads((output / "summary.json").read_text())["completed"] == 1
