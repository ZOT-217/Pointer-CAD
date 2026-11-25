"""Qwen3.5 initialization and checkpoint adapters for the older B+ model."""

from __future__ import annotations

import torch

from pcad_extended.networks.qwen35 import (
    LANGUAGE_TARGETS,
    VISION_TARGETS,
    load_qwen35,
    inject_lora,
    position_ids,
    new_hybrid_cache,
    language_forward,
    lora_report,
    load_processor,
)


def initialize_task_heads(model, checkpoint):
    """Explicit shape-compatible HEADS ONLY import; never LoRA/optimizer/native.

    Shape compatibility is a controlled initialization option, not evidence of
    calibration. Caller must compare losses on identical Qwen3.5 activations.
    """
    prefixes = ("grammar_head.", "numeric_heads.", "query_heads.", "feedback.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = saved["model"]
    current = model.state_dict()
    selected = {
        name: value for name, value in state.items() if name.startswith(prefixes)
    }
    expected = {name for name in current if name.startswith(prefixes)}
    if set(selected) != expected or any(
        selected[name].shape != current[name].shape for name in expected
    ):
        raise ValueError("old task-head schema differs; explicit migration required")
    model.load_state_dict(selected, strict=False)
    return {
        "source_step": saved.get("global_step"),
        "loaded": sorted(selected),
        "backbone_lora_optimizer_loaded": False,
    }


def build_model(
    grammar,
    device,
    *,
    model_path,
    vision_lora=False,
    attention_implementation="sdpa",
    gradient_checkpointing=False,
):
    """Shared Sketch/Pointer integration entry point; returns existing B+ model."""
    from .model import CRSExpandedPointerCAD

    model = CRSExpandedPointerCAD(
        qwen_model=str(model_path),
        dtype="bf16",
        use_lora=True,
        lora_rank=8,
        grammar_vocab_size=len(grammar),
        registry_context_mode="TYPE_POOLED",
        use_native_brep=True,
        numeric_profile="v05",
        native_efficient_attention=True,
        native_bf16_autocast=True,
        edge_owner_context=True,
        attention_implementation=attention_implementation,
        vision_lora=vision_lora,
    ).to(device)
    if not model.qwen35_backbone or model.brep is None:
        raise RuntimeError(
            "Qwen3.5 B+ requires the multimodal model and existing UV-Net/GNN"
        )
    if gradient_checkpointing:
        model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


CHECKPOINT_FORMAT = "pointer-bplus-qwen35-v1"


def checkpoint_payload(model, grammar_labels, *, global_step):
    """Portable B+ weights: current Qwen3.5 LoRA plus all task state, no optimizer.

    Formal trainers may persist optimizer/scheduler separately for SAME-backbone
    resumes. This boundary intentionally cannot resume a Qwen2.5 optimizer.
    """
    from .native_v05 import V06_GRAMMAR_SHA256, canonical_digest

    if not model.qwen35_backbone or model.numeric_profile != "v05":
        raise ValueError("expected Qwen3.5 B+ model with v0.5 numeric heads")
    if (
        len(grammar_labels) != 121
        or canonical_digest(list(grammar_labels)) != V06_GRAMMAR_SHA256
    ):
        raise ValueError("expected canonical v0.6 grammar labels")
    configs = list(model.language_model.peft_config.values())
    if any(c.r != 8 or c.lora_alpha != 32 for c in configs):
        raise ValueError(
            "checkpoint schema currently supports canonical rank=8 alpha=32 only"
        )
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {
        n: t.detach().cpu()
        for n, t in model.state_dict().items()
        if n in trainable or not n.startswith("base_model.")
    }
    payload = {
        "format": CHECKPOINT_FORMAT,
        "global_step": int(global_step),
        "model": state,
        "metadata": {
            "backbone_model_type": "qwen3_5",
            "model_path": model.configured_base_model,
            "hidden_size": model.hidden_dim,
            "grammar_classes": list(grammar_labels),
            "grammar_vocabulary_sha256": V06_GRAMMAR_SHA256,
            "vision_lora": model.vision_lora,
            "numeric_profile": model.numeric_profile,
            "lora_rank": 8,
            "lora_alpha": 32,
            "trainable_shapes": {n: list(t.shape) for n, t in state.items()},
        },
    }
    if hasattr(model, "unified_config"):
        payload["metadata"].update(
            unified_config=model.unified_config,
            sketch_version=model.sketch_version,
            numeric_role_registry=list(
                __import__("models.crs_pointercad.numeric_v2", fromlist=["ROLES"]).ROLES
            ),
            numeric_output_units="SI",
        )
        payload["metadata"].update(getattr(model, "initialization_metadata", {}))
    return payload


def load_checkpoint(saved, device, *, model_path=None):
    """Load only the explicit new format; old 62502 heads use the separate API."""
    from .native_v05 import V06_GRAMMAR_SHA256, canonical_digest

    meta = saved.get("metadata", {})
    labels = meta.get("grammar_classes", [])
    if (
        saved.get("format") != CHECKPOINT_FORMAT
        or meta.get("backbone_model_type") != "qwen3_5"
        or meta.get("hidden_size") != 2048
        or meta.get("numeric_profile") != "v05"
        or len(labels) != 121
        or canonical_digest(labels) != V06_GRAMMAR_SHA256
        or meta.get("grammar_vocabulary_sha256") != V06_GRAMMAR_SHA256
        or meta.get("lora_rank") != 8
        or meta.get("lora_alpha") != 32
    ):
        raise ValueError("checkpoint is not the explicit Qwen3.5 B+ schema")
    model = build_model(
        {v: i for i, v in enumerate(labels)},
        device,
        model_path=model_path or meta["model_path"],
        vision_lora=meta["vision_lora"],
    )
    if "unified_config" in meta:
        from .unified import attach_contract

        attach_contract(model, meta["unified_config"], restoring=True)
        model.initialization_metadata = {
            k: meta[k]
            for k in (
                "initialization_id",
                "code_commit",
                "model_revision",
                "tokenizer_revision",
                "initialization_seed",
                "numeric_anchor_token_id",
                "calibration",
            )
            if k in meta
        }
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    expected = {
        n: t
        for n, t in model.state_dict().items()
        if n in trainable or not n.startswith("base_model.")
    }
    state = saved["model"]
    if set(state) != set(expected) or any(
        state[n].shape != t.shape or state[n].dtype != t.dtype
        for n, t in expected.items()
    ):
        raise ValueError("Qwen3.5 checkpoint task/LoRA keys or shapes differ")
    model.load_state_dict(state, strict=False)
    return model.eval(), tuple(labels), int(saved["global_step"])
