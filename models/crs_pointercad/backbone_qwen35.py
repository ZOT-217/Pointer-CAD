"""Qwen3.5 multimodal boundary; task objectives remain in the B+ model.

Requires the Qwen3.5 implementation with chunked DeltaNet cache support in
Transformers 5.14.0.dev0 (the locally validated environment). Never converts
hybrid caches into legacy tuples or uses the text-only pretrained loader.
"""

from __future__ import annotations

import torch
from torch import nn

LANGUAGE_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
VISION_TARGETS = ("qkv", "proj")  # attention only; merger and MLP remain frozen


def load_qwen35(path, *, dtype, attention_implementation="sdpa"):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "qwen3_5":
        raise ValueError("Qwen3.5 multimodal configuration required")
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        config=config,
        dtype=dtype,
        attn_implementation=attention_implementation,
        local_files_only=True,
        output_loading_info=True,
    )
    if (
        loading.get("missing_keys")
        or loading.get("mismatched_keys")
        or loading.get("error_msgs")
    ):
        raise RuntimeError(f"incomplete Qwen3.5 multimodal load: {loading}")
    model.pointercad_loading_info = loading
    if config.vision_config.out_hidden_size != config.text_config.hidden_size:
        raise ValueError("visual merger / language hidden dimension mismatch")
    if not all(
        hasattr(model.model, field)
        for field in ("visual", "language_model", "get_rope_index")
    ):
        raise TypeError(
            "installed Transformers lacks the supported multimodal interface"
        )
    model.requires_grad_(False)
    model.model.visual.eval()
    return model


def inject_lora(model, *, rank, alpha, dropout, language=True, vision=False):
    from peft import LoraConfig, inject_adapter_in_model

    for enabled, module, targets in (
        (language, model.model.language_model, LANGUAGE_TARGETS),
        (vision, model.model.visual, VISION_TARGETS),
    ):
        if not enabled:
            continue
        names = {
            name.rsplit(".", 1)[-1]
            for name, child in module.named_modules()
            if isinstance(child, nn.Linear)
        }
        missing = set(targets) - names
        if missing:
            raise ValueError(f"Qwen3.5 LoRA projections missing: {sorted(missing)}")
        target_names = [
            name
            for name, child in module.named_modules()
            if isinstance(child, nn.Linear)
            and name.rsplit(".", 1)[-1] in targets
            and (module is model.model.language_model or ".attn." in name)
        ]
        # Full names avoid catching visual.patch_embed.proj (a Conv3d) through
        # PEFT's suffix matching. Vision adapters are attention-only.
        inject_adapter_in_model(
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_names,
                bias="none",
            ),
            module,
        )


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


def new_hybrid_cache(model):
    """Keep the configured FP32 recurrent state independent of BF16 conv/KV.

    Transformers 5.14 LinearAttentionLayer initializes BOTH states with the
    conv tensor's dtype. DeltaNet computes its final state in FP32; rounding it
    at each append is avoidable error. This local subclass only fixes storage;
    attention, convolution, recurrent updates and sequence accounting stay HF.
    """
    from transformers.cache_utils import DynamicCache, LinearAttentionLayer

    class FP32RecurrentLayer(LinearAttentionLayer):
        def lazy_initialization(self, conv_states=None, recurrent_states=None):
            super().lazy_initialization(
                conv_states=conv_states, recurrent_states=recurrent_states
            )
            if (
                recurrent_states is not None
                and self.recurrent_states.dtype != torch.float32
            ):
                self.recurrent_states = self.recurrent_states.float()
                torch._dynamo.mark_static_address(self.recurrent_states)

    cache = DynamicCache(config=model.config.text_config)
    for i, kind in enumerate(model.config.text_config.layer_types):
        if kind == "linear_attention":
            cache.layers[i] = FP32RecurrentLayer()
    return cache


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


def load_processor(path):
    from transformers import AutoProcessor, AutoConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    for token, field in (
        ("<|image_pad|>", "image_token_id"),
        ("<|vision_start|>", "vision_start_token_id"),
        ("<|vision_end|>", "vision_end_token_id"),
    ):
        if processor.tokenizer.convert_tokens_to_ids(token) != getattr(config, field):
            raise ValueError(f"processor/model special-token mismatch: {token}")
    processor.pointercad_chat_template_kwargs = {"enable_thinking": False}
    return processor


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
