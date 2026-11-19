"""One Qwen3.5/Sketch2.1/Pointer initialization and configuration contract."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from .backbone_qwen35 import build_model, load_processor
from .numeric_v2 import (
    ROLES,
    NumericEncoder,
    NumericFeedbackConfig,
    ResidualNumericEncoder,
    NumericTargetConfig,
)
from .selection import configure_pointer
from .sketch_v2 import VERSION


def validate_config(config, required_roles=()):
    b, s, p = (config[k] for k in ("backbone", "sketch", "pointer"))
    if (
        b["family"] != "qwen3_5"
        or b["vision_views"] != 8
        or (b["language_lora_rank"], b["language_lora_alpha"]) != (8, 32)
    ):
        raise ValueError("unsupported unified backbone contract")
    if s["representation"] not in (VERSION, "sketch-v2.2") or s[
        "numeric_encoder"
    ] not in ("N0", "N1"):
        raise ValueError("unsupported Sketch contract")
    if not p["full_candidate_bank"] or not p["historical_candidates"]:
        raise ValueError("full historical CandidateBank is mandatory")
    if p["gnn_feedback_mode"] not in ("raw", "graph_enriched") or p[
        "gnn_context_scale"
    ] not in (0.1, 0.01):
        raise ValueError("unsupported GNN control")
    if p["objective"] not in (
        "single_target_ce",
        "remaining_set_bce",
        "remaining_set_softmax",
    ):
        raise ValueError("unsupported pointer objective")
    if p["remaining_set"] != (p["objective"] != "single_target_ce"):
        raise ValueError("pointer objective and remaining_set disagree")
    if (
        s["target_role_scales"]["length"] != s["target_length_scale"]
        or s["target_role_scales"]["angle"] != s["target_angle_scale"]
    ):
        raise ValueError("target role scales disagree with named length/angle scales")
    target = NumericTargetConfig(
        s["numeric_target"],
        s["target_role_scales"],
        s.get("target_role_transforms", {}),
    )
    target.scales(required_roles)
    feedback = NumericFeedbackConfig(
        length_scale=s["feedback_length_scale"],
        angle_scale=s["feedback_angle_scale"],
        role_scales=s["feedback_role_scales"],
    )
    for role in required_roles:
        feedback.scale(role)
    return feedback, target


def attach_contract(
    model, config, *, processor=None, calibration=None, restoring=False
):
    """Attach topology before loading checkpoint tensors. Never calibrate on load."""
    feedback, target = validate_config(config)
    s, p = config["sketch"], config["pointer"]
    device = next(model.parameters()).device
    if s["numeric_encoder"] == "N1":
        if restoring:
            anchor = torch.zeros(model.hidden_dim, device=device)
        else:
            ids = processor.tokenizer.encode(" ", add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError("actual Qwen tokenizer space is not one token")
            anchor = model.base_model.get_input_embeddings().weight[ids[0]].detach()
            model.numeric_anchor_token_id = ids[0]
        encoder = ResidualNumericEncoder(anchor, feedback).to(device)
        if not restoring:
            if calibration is None:
                raise ValueError("N1 requires training-only calibration")
            encoder.calibrate(*calibration)
    else:
        encoder = NumericEncoder(model.hidden_dim, feedback).to(device)
    for i, r in enumerate(ROLES):
        if feedback.role_scales.get(r, 1.0) is None:
            encoder.feedback_scales[i] = float("nan")
    model.numeric_encoder = encoder
    model.numeric_target_config = target
    if s.get("integer_classes"):
        from .numeric_v2 import configure_integer_head

        configure_integer_head(model, s["integer_classes"])
    model.sketch_version = VERSION
    mode = (
        ("P3" if p["no_repeat"] else "P2")
        if p["remaining_set"]
        else ("P1" if p["no_repeat"] else "P0")
    )
    configure_pointer(
        model,
        mode,
        random_order=p["random_order"],
        objective="softmax" if p["objective"] == "remaining_set_softmax" else "bce",
    )
    model.gnn_candidate_context = p["gnn_candidate_context"]
    model.gnn_context_scale = p["gnn_context_scale"]
    model.gnn_feedback_mode = p["gnn_feedback_mode"]
    model.pointer_topology = p.get("topology_eligibility", False)
    model.unified_config = deepcopy(config)
    if s["representation"] == "sketch-v2.2":
        from .numeric_v22 import attach_v22

        attach_v22(model)
    return model


def create_model(config, grammar, device, *, calibration):
    validate_config(config)
    torch.manual_seed(config["initialization_seed"])
    processor = load_processor(config["backbone"]["model_path"])
    model = build_model(
        grammar,
        device,
        model_path=config["backbone"]["model_path"],
        vision_lora=config["backbone"]["vision_lora"],
    )
    attach_contract(model, config, processor=processor, calibration=calibration)
    return model, processor


def factory(args, device):
    from .backbone_qwen35 import load_checkpoint

    if not args.initialization:
        raise ValueError("shared step-0 initialization is required")
    saved = torch.load(
        args.initialization, map_location="cpu", weights_only=False, mmap=True
    )
    if saved.get("global_step") != 0 or not saved["metadata"].get("initialization_id"):
        raise ValueError("expected immutable unified step-0 package")
    model, labels, _ = load_checkpoint(saved, device)
    return dict(
        model=model,
        processor=load_processor(model.configured_base_model),
        grammar={x: i for i, x in enumerate(labels)},
        metadata=dict(saved["metadata"], model_family="Qwen3.5-2B"),
    )
