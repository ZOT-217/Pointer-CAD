"""Fixed causal numeric slots. Outputs/sidecars remain in physical SI units."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn

ROLES = ("length", "angle", "direction", "knot", "weight", "integer", "scalar")


def numeric_role(kind, path="", component=""):
    """Only causal field/type information; never statistics of future values."""
    if kind == "INTEGER":
        return "integer"
    if kind == "LENGTH":
        return "length"
    if kind == "ANGLE":
        return "angle"
    field = path + "." + str(component or "")
    if "knots[" in field:
        return "knot"
    if "weights[" in field:
        return "weight"
    if any(s in field for s in ("axis", "normal", "direction", "reference_vector")):
        return "direction"
    return "scalar"


@dataclass(frozen=True)
class NumericFeedbackConfig:
    version: str = "sketch-v2-numeric-v1"
    length_scale: float = 0.1
    angle_scale: float = math.pi

    def __post_init__(self):
        if self.version != "sketch-v2-numeric-v1":
            raise ValueError("unsupported numeric feedback version")
        if any(not math.isfinite(v) or v <= 0 for v in (self.length_scale, self.angle_scale)):
            raise ValueError("feedback scales must be positive and finite")

    def scale(self, role):
        if role not in ROLES:
            raise ValueError(f"unknown numeric role {role}")
        return {"length": self.length_scale, "angle": self.angle_scale}.get(role, 1.0)

    def normalize(self, value, role):
        return value / self.scale(role)

    def physical(self, value, role):
        return value * self.scale(role)


class NumericEncoder(nn.Module):
    """SI scalar + role -> hidden size, one position, without clipping.

    asinh is an invertible feature transform, retaining large knot domains.
    Feedback scale is independent of the SI regression objective.
    """
    def __init__(self, hidden_dim, config=None):
        super().__init__()
        self._config = config or NumericFeedbackConfig()
        self.register_buffer("feedback_scales", torch.tensor([self.config.scale(r) for r in ROLES], dtype=torch.float64))
        self.role_embedding = nn.Embedding(len(ROLES), 32)
        self.projection = nn.Sequential(nn.Linear(33, 128), nn.SiLU(), nn.Linear(128, hidden_dim))

    def forward(self, values, roles):
        device = self.role_embedding.weight.device
        values = torch.as_tensor(values, device=device, dtype=torch.float32)
        ids = torch.tensor([ROLES.index(r) for r in roles], device=device)
        scales = self.feedback_scales[ids].to(values.dtype)
        if values.ndim != 1 or len(roles) != len(values) or not torch.isfinite(values).all():
            raise ValueError("numeric feedback must be aligned finite scalars")
        features = torch.cat((torch.asinh(values / scales).unsqueeze(-1),
                              self.role_embedding(ids).float()), -1)
        return self.projection(features.to(self.projection[0].weight.dtype))

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value
        self.feedback_scales.copy_(self.feedback_scales.new_tensor([value.scale(r) for r in ROLES]))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._config = NumericFeedbackConfig(length_scale=float(self.feedback_scales[0]),
                                             angle_scale=float(self.feedback_scales[1]))


def enable_numeric_v2(model, config=None):
    """Explicit checkpoint upgrade: add only a fresh feedback encoder."""
    if getattr(model, "numeric_encoder", None) is not None:
        raise ValueError("numeric v2 already enabled")
    model.numeric_encoder = NumericEncoder(model.hidden_dim, config).to(next(model.parameters()).device)
    return model


def inject_numeric_feedback(model, embeddings, slots):
    if not slots:
        return embeddings
    if getattr(model, "numeric_encoder", None) is None:
        raise ValueError("v2 slots require an explicitly enabled NumericEncoder")
    positions = [s["model_position"] for s in slots]
    if len(set(positions)) != len(positions) or any(p < 0 or p >= embeddings.shape[1] for p in positions):
        raise ValueError("duplicate or out-of-bounds numeric slots")
    values = [s["value"] for s in slots]
    encoded = model.numeric_encoder(values, [s["numeric_role"] for s in slots])
    result = embeddings.clone()
    result[:, positions, :] = encoded.to(embeddings.dtype)
    return result


def calibrated_mse(prediction, target, *, residual_scale=1.0, coefficient=1.0):
    if residual_scale <= 0 or coefficient < 0:
        raise ValueError("invalid regression calibration")
    return coefficient * ((prediction.float() - target.float()) / residual_scale).square().mean()
