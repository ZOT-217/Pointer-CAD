"""v2.2 small categorical heads and exact positive scalar parameterization."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from scripts.sketch_v22_codec import (
    VERSION,
    ROLES,
    MAX_DEGREE,
    positive_decode,
    decode_count,
    nonnegative_decode,
    CONTRACT_VERSION,
)


class StructuredNumericHeads(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.degree = nn.Linear(hidden, MAX_DEGREE + 1)
        self.count_hi = nn.Linear(hidden, 256)
        self.count_lo = nn.Linear(hidden, 256)
        self.knot_decision = nn.Linear(hidden, 2)
        # Semantic role feedback is distinct while legacy N1 scale/anchor stays.
        self.role_feedback = nn.Embedding(len(ROLES), hidden)
        nn.init.zeros_(self.role_feedback.weight)


def attach_v22(model, seed=20261103):
    if getattr(model, "numeric_integer_head", None) is not None:
        raise ValueError("v2.2 requires fresh step0, not v2.1 integer checkpoint")
    if not hasattr(model, "numeric_v22_heads"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model.numeric_v22_heads = StructuredNumericHeads(model.hidden_dim).to(
                next(model.parameters()).device
            )
    model.sketch_version = VERSION
    model.unified_config["sketch"]["representation"] = VERSION
    model.unified_config["sketch"]["numeric_payload_schema"] = VERSION
    model.unified_config["sketch"].pop("integer_classes", None)
    return model


def enable_operation_contract(model):
    """Explicit target-contract upgrade; weights/optimizer are not reinitialized."""
    model.unified_config["sketch"]["numeric_contract_version"] = CONTRACT_VERSION
    return model


def require_operation_contract(model):
    if (
        model.unified_config["sketch"].get("numeric_contract_version")
        != CONTRACT_VERSION
    ):
        raise ValueError(
            "numeric operation contract changed: explicitly upgrade old diagnostic checkpoint before training/inference"
        )


def count_logits(heads, hidden, minimum, high=None):
    hi = heads.count_hi(hidden).float()
    lo = heads.count_lo(hidden).float()
    minimum = torch.as_tensor(minimum, device=hi.device, dtype=torch.long).reshape(-1)
    hi = hi.masked_fill(
        torch.arange(256, device=hi.device)[None, :] < (minimum // 256)[:, None],
        -torch.inf,
    )
    if high is None:
        high = hi.argmax(-1)
    lower = torch.where(
        high == minimum // 256, minimum % 256, torch.zeros_like(minimum)
    )
    lo = lo.masked_fill(
        torch.arange(256, device=lo.device)[None, :] < lower[:, None], -torch.inf
    )
    return hi, lo


def scalar_objective(
    model, raw, hidden, targets, sources, base_losses, base_predictions
):
    """One differentiable objective, physical diagnostics; no own-target feedback."""
    if any(s["v22"].get("contract") == CONTRACT_VERSION for s in sources):
        require_operation_contract(model)
    heads = model.numeric_v22_heads
    hidden = hidden.to(heads.degree.weight.dtype)
    losses = base_losses.clone()
    pred = base_predictions.clone()
    groups = {}
    for i, s in enumerate(sources):
        groups.setdefault(s["v22"]["role"], []).append(i)
    for role, indices in groups.items():
        idx = torch.tensor(indices, device=raw.device)
        hs = hidden[idx]
        z = raw[idx].float()
        ts = targets[idx]
        payloads = [sources[i]["v22"] for i in indices]
        if role == "degree":
            logits = heads.degree(hs).float()
            logits[:, 0] = -torch.inf
            losses[idx] = F.cross_entropy(logits, ts.long(), reduction="none")
            pred[idx] = logits.argmax(-1).float()
        elif role == "count":
            labels = ts.long()
            hi, lo = count_logits(
                heads, hs, [p["minimum"] for p in payloads], labels // 256
            )
            losses[idx] = (
                F.cross_entropy(hi, labels // 256, reduction="none")
                + F.cross_entropy(lo, labels % 256, reduction="none")
            ) / 2
            ph, pl = count_logits(heads, hs, [p["minimum"] for p in payloads])
            pred[idx] = (ph.argmax(-1) * 256 + pl.argmax(-1)).float()
        elif role == "knot_initial":
            losses[idx] = (z - torch.asinh(ts / 10.0)).square()
            pred[idx] = 10.0 * torch.sinh(z)
        elif role == "knot_step":
            logits = heads.knot_decision(hs).float()
            labels = torch.tensor([p["decision"] for p in payloads], device=z.device)
            expected = z.new_tensor(
                [p["target"] if p["decision"] else 0.0 for p in payloads]
            )
            losses[idx] = (
                F.cross_entropy(logits, labels, reduction="none")
                + labels * (z - expected).square()
            )
            previous = z.new_tensor([p["previous"] for p in payloads])
            pred[idx] = previous + logits.argmax(-1) * 10.0 * F.softplus(z)
        elif role == "nonnegative_length":
            expected = z.new_tensor([p["target"] for p in payloads])
            losses[idx] = (z - expected).square()
            pred[idx] = 0.1 * z.square()
        elif role in ["positive_length", "positive_weight"]:
            expected = z.new_tensor([p["target"] for p in payloads])
            losses[idx] = (z - expected).square()
            pred[idx] = F.softplus(z) * (0.1 if role == "positive_length" else 1.0)
    if not torch.isfinite(losses).all():
        raise ValueError("nonfinite v2.2 target objective")
    return losses, pred


@torch.no_grad()
def decode_site(model, hidden, raw, context):
    if context.get("parameter_role") in (
        "ChamferDistance",
        "ShellThickness",
        "AlongDistance",
        "AgainstDistance",
        "BooleanTolerance",
    ):
        require_operation_contract(model)
    role = context["role"]
    h = hidden.to(model.numeric_v22_heads.degree.weight.dtype).reshape(1, -1)
    heads = model.numeric_v22_heads
    z = float(raw)
    detail = {"schema": VERSION, "role": role}
    if role == "degree":
        logits = heads.degree(h).float()
        logits[:, 0] = -torch.inf
        value = int(logits.argmax(-1))
        detail["degree"] = value
    elif role == "count":
        hi, lo = count_logits(heads, h, [context.get("minimum", 0)])
        payload = [int(hi.argmax(-1)), int(lo.argmax(-1))]
        value = decode_count(payload, context.get("minimum", 0))
        detail["bytes_be"] = payload
    elif role == "knot_initial":
        value = 10.0 * math.sinh(z)
        detail["initial"] = value
    elif role == "knot_step":
        decision = int(heads.knot_decision(h).argmax(-1))
        previous = context["previous"]
        detail["decision"] = "ADVANCE" if decision else "REPEAT"
        value = previous
        if decision:
            delta = positive_decode(z, 10.0)
            value = previous + delta
            detail["delta"] = delta
            if value <= previous:
                raise ValueError("knot advance lost at float64 precision")
    elif role == "nonnegative_length":
        value = nonnegative_decode(z)
    elif role in ["positive_length", "positive_weight"]:
        value = positive_decode(z, 0.1 if role == "positive_length" else 1.0)
    else:
        return None, detail
    if not math.isfinite(value):
        raise ValueError("nonfinite structured numeric decode")
    return value, detail
