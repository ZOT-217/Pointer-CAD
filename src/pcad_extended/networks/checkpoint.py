"""Strict trainable-state checkpoints; base and frozen point weights are references."""

import torch
from pcad_extended import VERSION, CONTRACT
from pcad_extended.representation.grammar import VOCABULARY

FORMAT = CONTRACT + "-rgb-point-training-v1"


def state_keys(model):
    return {n for n, p in model.named_parameters() if p.requires_grad} | {
        n
        for n, _ in model.named_buffers()
        if not n.startswith(("backbone.", "point_conditioner.encoder."))
    }


def model_state(model):
    keys = state_keys(model)
    return {
        n: t.detach().cpu().clone() for n, t in model.state_dict().items() if n in keys
    }


def load_model_state(model, saved):
    if (
        saved.get("contract") != CONTRACT
        or saved["format"] != FORMAT
        or tuple(saved["vocabulary"]) != tuple(VOCABULARY)
    ):
        raise ValueError("checkpoint_vocabulary_or_architecture_mismatch")
    expected = state_keys(model)
    if set(saved["model"]) != expected:
        raise ValueError(
            "checkpoint_trainable_state_mismatch:"
            + str(sorted(expected ^ set(saved["model"])))
        )
    result = model.load_state_dict(saved["model"], strict=False)
    if result.unexpected_keys:
        raise ValueError(result.unexpected_keys)


def inference_payload(model, config, step):
    return {
        "format": FORMAT,
        "contract": CONTRACT,
        "supervision": VERSION,
        "vocabulary": list(VOCABULARY),
        "config": config,
        "global_step": step,
        "model": model_state(model),
        "point_encoder": (
            {
                "weights": config["point_weights"],
                "frozen": True,
                "feature_dim": 972,
                "tokens": 128,
                "grid_size_m": 0.001,
                "center": False,
                "scale": 1.0,
            }
            if config.get("point_weights") is not None
            else None
        ),
    }
