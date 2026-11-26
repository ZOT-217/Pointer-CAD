"""Shared Qwen and adapter construction for CadQuery training and generation."""

import json
import os
import time

import torch

from cadquery_baseline.conditioning import image_point
from pcad_extended.networks import qwen35 as backbone

FORMAT = "exp3-oneshot-ddp-v2"


def phase(name):
    import resource

    print(
        json.dumps(
            {
                "phase": name,
                "rank": int(os.environ.get("RANK", 0)),
                "unix_time": time.time(),
                "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        ),
        flush=True,
    )


def build(config, device):
    phase("qwen_load_start")
    model = backbone.load_qwen35(
        config["model"], dtype=torch.bfloat16, attention_implementation="sdpa"
    )
    phase("qwen_load_done")
    backbone.inject_lora(
        model,
        rank=config["lora_rank"],
        alpha=config["lora_alpha"],
        dropout=0.0,
        language=True,
        vision=False,
    )
    model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False
    phase("qwen_to_device_start")
    model = model.to(device)
    phase("qwen_to_device_done")
    phase("point_model_init_start")
    model = (
        image_point.ImagePointModel(model, config)
        if image_point.enabled(config)
        else model
    )
    phase("point_model_init_done")
    return model


def load_adapter(model, saved):
    if saved["format"] not in ("exp3-oneshot-lora-v1", FORMAT, image_point.FORMAT):
        raise ValueError("unknown checkpoint format")
    expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(expected) != set(saved["model"]) or any(
        expected[n].shape != v.shape for n, v in saved["model"].items()
    ):
        raise ValueError("adapter configuration mismatch")
    model.load_state_dict(saved["model"], strict=False)
