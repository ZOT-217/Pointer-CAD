"""Qwen3.5 position and forward adapters for PCAD action sequences."""

from __future__ import annotations

import torch
from torch import nn

from cad_backbones.qwen35 import new_hybrid_cache


def position_ids(model, input_ids, attention_mask, image_grid_thw):
    """Four axes: physical text offsets, then official temporal/height/width.

    B+ appends action tokens itself, so modality ids are reconstructed from the
    validated image token ID. This interface intentionally supports RGB images
    only. No mutable global rope_deltas are used across independent actions.
    """
    if torch.any(input_ids == model.config.video_token_id):
        raise ValueError("B+ Qwen3.5 adapter accepts RGB images, not video")
    mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    types = (input_ids == model.config.image_token_id).long()
    if types.any() and image_grid_thw is None:
        raise ValueError("image tokens require image_grid_thw")
    vision, _ = model.model.get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=types,
        image_grid_thw=image_grid_thw,
        attention_mask=mask,
    )
    physical = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return torch.cat((physical.unsqueeze(0), vision), dim=0)


def language_forward(model, embeddings, attention_mask, positions, **kwargs):
    # Older B+ callers supply physical cache_position. HF 5.14 derives it from
    # DynamicCache. Check rather than forwarding an obsolete attention kwarg.
    offset = kwargs.pop("cache_position", None)
    past = kwargs.get("past_key_values")
    if kwargs.get("use_cache", False) and past is None:
        past = kwargs["past_key_values"] = new_hybrid_cache(model)
    if past is not None:
        for layer in past.layers:
            state = getattr(layer, "recurrent_states", None)
            if state is not None and state.dtype != torch.float32:
                raise ValueError(
                    "Qwen3.5 recurrent cache must preserve FP32 state; rebuild prefill"
                )
    if offset is not None:
        start = past.get_seq_length() if past is not None else 0
        expected = torch.arange(
            start, start + embeddings.shape[1], device=offset.device
        )
        if not torch.equal(offset, expected):
            raise ValueError(
                "hybrid cache offset differs from appended token positions"
            )
    kwargs.setdefault("use_cache", False)
    return model.model.language_model(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        position_ids=positions,
        **kwargs,
    )


def lora_report(model):
    rows = []
    excluded = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            rows.append(
                {
                    "module": name,
                    "parameters": sum(
                        p.numel() for p in module.parameters() if p.requires_grad
                    ),
                }
            )
        elif (
            isinstance(module, nn.Linear)
            and "base_layer" not in name
            and "lora_" not in name
        ):
            excluded.append(name)
    parameters = sum(row["parameters"] for row in rows)
    return {
        "modules": rows,
        "excluded_linear_modules": excluded,
        "parameters": parameters,
        "parameter_bytes": sum(
            p.numel() * p.element_size()
            for n, p in model.named_parameters()
            if p.requires_grad and "lora_" in n
        ),
        "adamw_fp32_moment_bytes": parameters * 8,
        "adamw_same_dtype_moment_bytes": 2
        * sum(
            p.numel() * p.element_size()
            for n, p in model.named_parameters()
            if p.requires_grad and "lora_" in n
        ),
    }
