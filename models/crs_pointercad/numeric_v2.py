"""Fixed causal numeric slots. Outputs/sidecars remain in physical SI units."""

from dataclasses import dataclass, asdict, field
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
    role_scales: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.version != "sketch-v2-numeric-v1":
            raise ValueError("unsupported numeric feedback version")
        if any(
            not math.isfinite(v) or v <= 0
            for v in (self.length_scale, self.angle_scale)
        ):
            raise ValueError("feedback scales must be positive and finite")

    def scale(self, role):
        if role not in ROLES:
            raise ValueError(f"unknown numeric role {role}")
        value = self.role_scales.get(
            role,
            {"length": self.length_scale, "angle": self.angle_scale}.get(role, 1.0),
        )
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"uncalibrated numeric feedback role: {role}")
        return value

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
        self.register_buffer(
            "feedback_scales",
            torch.tensor(
                [
                    float("nan")
                    if self.config.role_scales.get(r, 1.0) is None
                    else self.config.scale(r)
                    for r in ROLES
                ],
                dtype=torch.float64,
            ),
        )
        self.role_embedding = nn.Embedding(len(ROLES), 32)
        self.projection = nn.Sequential(
            nn.Linear(33, 128), nn.SiLU(), nn.Linear(128, hidden_dim)
        )

    def forward(self, values, roles):
        device = self.role_embedding.weight.device
        values = torch.as_tensor(values, device=device, dtype=torch.float32)
        ids = torch.tensor([ROLES.index(r) for r in roles], device=device)
        scales = self.feedback_scales[ids].to(values.dtype)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(
                "uncalibrated required numeric feedback role; explicit override required"
            )
        if (
            values.ndim != 1
            or len(roles) != len(values)
            or not torch.isfinite(values).all()
        ):
            raise ValueError("numeric feedback must be aligned finite scalars")
        features = torch.cat(
            (
                torch.asinh(values / scales).unsqueeze(-1),
                self.role_embedding(ids).float(),
            ),
            -1,
        )
        return self.projection(features.to(self.projection[0].weight.dtype))

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value
        self.feedback_scales.copy_(
            self.feedback_scales.new_tensor(
                [
                    float("nan")
                    if value.role_scales.get(r, 1.0) is None
                    else value.scale(r)
                    for r in ROLES
                ]
            )
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._config = NumericFeedbackConfig(
            length_scale=float(self.feedback_scales[0]),
            angle_scale=float(self.feedback_scales[1]),
            role_scales={
                r: (
                    float(self.feedback_scales[i])
                    if math.isfinite(float(self.feedback_scales[i]))
                    else None
                )
                for i, r in enumerate(ROLES)
                if i > 1 and float(self.feedback_scales[i]) != 1.0
            },
        )


def enable_numeric_v2(model, config=None):
    """Explicit checkpoint upgrade: add only a fresh feedback encoder."""
    if getattr(model, "numeric_encoder", None) is not None:
        raise ValueError("numeric v2 already enabled")
    model.numeric_encoder = NumericEncoder(model.hidden_dim, config).to(
        next(model.parameters()).device
    )
    return model


def inject_numeric_feedback(model, embeddings, slots):
    if not slots:
        return embeddings
    if getattr(model, "numeric_encoder", None) is None:
        raise ValueError("v2 slots require an explicitly enabled NumericEncoder")
    positions = [s["model_position"] for s in slots]
    if len(set(positions)) != len(positions) or any(
        p < 0 or p >= embeddings.shape[1] for p in positions
    ):
        raise ValueError("duplicate or out-of-bounds numeric slots")
    values = [s["value"] for s in slots]
    encoded = model.numeric_encoder(values, [s["numeric_role"] for s in slots])
    if getattr(model, "sketch_version", None) == "sketch-v2.2":
        from scripts.sketch_v22_codec import ROLES as STRUCTURED_ROLES

        if any("v22" not in s for s in slots):
            raise ValueError("v2.2 feedback missing semantic payload")
        ids = torch.tensor(
            [STRUCTURED_ROLES.index(s["v22"]["role"]) for s in slots],
            device=encoded.device,
        )
        encoded = encoded + model.numeric_v22_heads.role_feedback(ids)
    result = embeddings.clone()
    result[:, positions, :] = encoded.to(embeddings.dtype)
    return result


def calibrated_mse(prediction, target, *, residual_scale=1.0, coefficient=1.0):
    if residual_scale <= 0 or coefficient < 0:
        raise ValueError("invalid regression calibration")
    return (
        coefficient
        * ((prediction.float() - target.float()) / residual_scale).square().mean()
    )


class ResidualNumericEncoder(NumericEncoder):
    """N1: frozen actual Qwen space embedding + gated, training-calibrated N0."""

    def __init__(self, anchor, config=None, gate=0.05):
        super().__init__(anchor.numel(), config)
        self.register_buffer("anchor", anchor.detach().float().clone())
        self.register_buffer("residual_gain", torch.ones(()))
        self.gate = nn.Parameter(torch.tensor(float(gate)))

    @torch.no_grad()
    def calibrate(self, values, roles):
        if not values:
            raise ValueError("N1 gain requires nonempty training values")
        raw = super().forward(values, roles).float().norm(dim=-1).median()
        if not torch.isfinite(raw) or raw <= 0 or self.anchor.norm() <= 0:
            raise ValueError("invalid N1 calibration norms")
        self.residual_gain.copy_(self.anchor.norm() / raw)

    def forward(self, values, roles):
        return self.anchor + self.gate * self.residual_gain * super().forward(
            values, roles
        )


@dataclass(frozen=True)
class NumericTargetConfig:
    mode: str = "T1"
    role_scales: dict = field(
        default_factory=lambda: dict(
            length=0.1,
            angle=math.pi,
            direction=1.0,
            scalar=1.0,
            knot=None,
            weight=None,
            integer=None,
        )
    )

    role_transforms: dict = field(default_factory=dict)

    def __post_init__(self):
        if any(
            k not in ROLES or v not in ("linear", "asinh", "log")
            for k, v in self.role_transforms.items()
        ):
            raise ValueError("unsupported numeric role transform")
        if self.mode not in ("T0", "T1") or set(self.role_scales) != set(ROLES):
            raise ValueError("target mode/role registry mismatch")
        for role, value in self.role_scales.items():
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"invalid target scale for {role}")

    def scales(self, roles, device=None):
        values = []
        for role in roles:
            if role not in ROLES:
                raise ValueError(f"unknown numeric role {role}")
            value = 1.0 if self.mode == "T0" else self.role_scales[role]
            if value is None:
                raise ValueError(
                    f"uncalibrated required numeric target role: {role}; explicit role override required"
                )
            values.append(value)
        return torch.tensor(values, device=device, dtype=torch.float32)

    def encode(self, values, roles):
        result = values.float() / self.scales(roles, values.device).reshape(
            values.shape
        )
        flat = result.reshape(-1)
        columns = []
        for i, role in enumerate(roles):
            transform = (
                self.role_transforms.get(role, "linear")
                if self.mode == "T1"
                else "linear"
            )
            value = flat[i]
            if transform == "log":
                if not bool(value > 0):
                    raise ValueError("log weight target must be strictly positive")
                value = value.log()
            elif transform == "asinh":
                value = value.asinh()
            columns.append(value)
        return torch.stack(columns).reshape(values.shape) if columns else result

    def decode(self, values, roles):
        flat = values.float().reshape(-1)
        columns = []
        for i, role in enumerate(roles):
            transform = (
                self.role_transforms.get(role, "linear")
                if self.mode == "T1"
                else "linear"
            )
            value = flat[i]
            if transform == "log":
                value = value.exp()
            elif transform == "asinh":
                value = value.sinh()
            columns.append(value)
        result = (
            torch.stack(columns).reshape(values.shape) if columns else values.float()
        )
        # No clipping/repair: overflow and invalid geometry remain explicit failures.
        return result * self.scales(roles, values.device).reshape(values.shape)


def source_role(source):
    return numeric_role(
        source.get("numeric_kind", source.get("kind", "SCALAR")),
        source.get("json_path", source.get("field", "")),
        source.get("component", ""),
    )


def record_roles(kind):
    if kind in ("FRAME3", "PLANE3"):
        return ["length"] * 3 + ["direction"] * 9
    if kind == "AXIS3":
        return ["length"] * 3 + ["direction"] * 3
    if kind == "POINT3":
        return ["length"] * 3
    if kind == "DIRECTION3":
        return ["direction"] * 3
    if kind == "VECTOR3":
        return ["length"] * 3
    if kind == "ROTATION3":
        return ["angle"] * 3
    raise ValueError(f"unconfigured structured numeric target: {kind}")


def configure_integer_head(model, classes=257, seed=20261102):
    """Bounded research categorical integers; unchanged causal numeric slot.

    Values outside this explicit vocabulary fail admission, never clamp. This
    candidate is not the universal production representation for arbitrary counts.
    """
    if not 2 <= classes <= 8193:
        raise ValueError("unsupported integer vocabulary")
    if getattr(model, "numeric_integer_head", None) is not None:
        if model.numeric_integer_head.out_features != classes:
            raise ValueError("integer classes differ")
        return
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Linear(model.hidden_dim, classes)
    model.numeric_integer_head = head.to(device=next(model.parameters()).device)
