"""Optional, objective-independent CAD point conditioning (no tokenizer changes).

All public coordinates are CAD world metres. The asset reader converts the
existing explicitly named points_cad_mm field; ambiguous units are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn


@dataclass
class PointCloud:
    coord: torch.Tensor
    color: torch.Tensor | None = None  # RGB 0..255, not normalized
    normal: torch.Tensor | None = None

    def tensors(self, device):
        coord = torch.as_tensor(self.coord, dtype=torch.float32, device=device)
        if coord.ndim != 2 or coord.shape[1] != 3 or not len(coord):
            raise ValueError(
                "point cloud must contain nonempty [N,3] world-metre coordinates"
            )
        values = [coord]
        for value in (self.color, self.normal):
            values.append(
                torch.zeros_like(coord)
                if value is None
                else torch.as_tensor(value, dtype=torch.float32, device=device)
            )
        if any(x.shape != coord.shape or not torch.isfinite(x).all() for x in values):
            raise ValueError(
                "point coordinates/color/normal must be finite and aligned [N,3]"
            )
        if (values[1] < 0).any() or (values[1] > 255).any():
            raise ValueError("point colors must be RGB in [0,255]")
        return values


def load_pointcloud(record, *, kind="surface", required=False, supplement=True):
    """Reuse canonical AssetReader, including its AOSS mirror/range mappings.

    Missing assets return None, with no mesh reconstruction or path guessing.
    face_ids/UV are intentionally not inputs: target topology is not conditioning.
    """
    from cad_mllm_assets import AssetReader
    from cadquery_baseline.data.records import supplement_record

    if supplement:
        record = supplement_record(record)
    if kind not in ("surface", "interior"):
        raise ValueError("point-cloud kind must be surface or interior")
    key = "pointcloud_" + kind
    locator = record.get("assets", {}).get(key)
    if locator is None:
        if required:
            raise ValueError(
                f"{record.get('record_key')}: missing assets.{key} locator"
            )
        return None
    with AssetReader(locator) as stream, np.load(stream, allow_pickle=False) as arrays:
        if "points_cad_mm" not in arrays:
            raise ValueError(
                "expected points_cad_mm: coordinate frame/units are not implicit"
            )
        if "sample_key" in arrays and str(arrays["sample_key"]) != record.get(
            "record_key"
        ):
            raise ValueError("point-cloud sample_key differs from the requested record")
        if "coordinates" in arrays and str(arrays["coordinates"]) != "CAD_WORLD_MM":
            raise ValueError("point-cloud coordinate metadata must be CAD_WORLD_MM")
        coord = torch.from_numpy(
            np.array(arrays["points_cad_mm"] * 0.001, dtype=np.float32)
        )
        normal = (
            torch.from_numpy(np.array(arrays["normals"], dtype=np.float32))
            if "normals" in arrays
            else None
        )
        color = (
            torch.from_numpy(np.array(arrays["color"], dtype=np.float32))
            if "color" in arrays
            else None
        )
    cloud = PointCloud(coord, color, normal)
    cloud.tensors("cpu")
    return cloud


class FrozenUtonia(nn.Module):
    """Only the official 0.1.2 pretrained Small preset; explicit device, no warmup."""

    def __init__(
        self, *, weights=None, device="cpu", grid_size_m=0.001, relative_grid=None
    ):
        super().__init__()
        from importlib.metadata import version

        if version("point-transformer-v3") != "0.1.2":
            raise RuntimeError("this adapter requires point-transformer-v3==0.1.2")
        import point_transformer_v3 as ptv3

        if not math.isfinite(grid_size_m) or grid_size_m <= 0:
            raise ValueError("grid_size_m must be positive and finite")
        self.grid_size_m = grid_size_m
        if relative_grid is not None and (
            not math.isfinite(relative_grid) or relative_grid <= 0
        ):
            raise ValueError("relative_grid must be positive and finite")
        self.relative_grid = relative_grid
        self.model = (
            ptv3.load(
                "utonia_small",
                weights=weights,
                device=device,
                precision="fp32",
                warmup=False,
            )
            .requires_grad_(False)
            .eval()
        )

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, cloud: PointCloud):
        self.model.eval()
        coord, color, normal = cloud.tensors(next(self.model.parameters()).device)
        encoder_coord = coord
        grid = self.grid_size_m
        if self.relative_grid is not None:
            encoder_coord = normalize_utonia_coord(coord)
            grid = self.relative_grid
        features = self.model.embed(
            encoder_coord,
            color,
            normal,
            grid_size=grid,
            scale=1.0,
            center=False,
            pick="first",
        )
        if (
            features.ndim != 2
            or features.shape[0] != len(coord)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Utonia must return finite input-aligned [N,C] features")
        # embed uses inference_mode internally. Clone outside it so Linear can
        # save the features for projector backward without inference tensors.
        return features.detach().clone(), coord


def normalize_utonia_coord(coord):
    """Isotropic normalization followed by XY box centering and Z flooring."""
    centered = coord - coord.mean(0)
    radius = centered.norm(dim=1).max()
    unit = centered * (2.0 / radius.clamp_min(torch.finfo(coord.dtype).tiny))
    low, high = unit.amin(0), unit.amax(0)
    offset = torch.stack(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
    return unit - offset


@torch.no_grad()
def fps_indices(xyz, center, count):
    """Return up to count anchors on lexicographically ordered unique XYZ."""
    chosen = torch.empty(min(count, len(xyz)), dtype=torch.long, device=xyz.device)
    distance = torch.full((len(xyz),), torch.inf, device=xyz.device)
    index = ((xyz - center) ** 2).sum(1).argmax()
    for i in range(len(chosen)):
        chosen[i] = index
        distance = torch.minimum(distance, ((xyz - xyz[index]) ** 2).sum(1))
        index = distance.argmax()
    return chosen


@dataclass
class PointTokens:
    embeddings: torch.Tensor  # [B,128,H], including masked zeros
    mask: torch.Tensor  # [B,128], True for occupied local regions


@torch.no_grad()
def spatial_reduce(features, coord, count=128, *, anchor_features=False):
    """Deterministic FPS anchors + local Voronoi means, never one global mean.

    Lexicographic unique coordinates fix tie order. Repeated coordinates are
    averaged first. Small/degenerate clouds use an explicitly masked equivalent.
    Geometry per region: world centroid, local extent, cloud centroid and extent.
    No unit-sphere scaling, random sampling, axis rotation or mesh work.
    """
    if features.ndim != 2 or coord.shape != (len(features), 3) or not len(coord):
        raise ValueError(
            "expected aligned nonempty features [N,C] and coordinates [N,3]"
        )
    if not torch.isfinite(features).all() or not torch.isfinite(coord).all():
        raise ValueError("nonfinite point features or coordinates")
    if count < 1:
        raise ValueError("count must be positive")
    xyz, inverse, repeats = torch.unique(
        coord, dim=0, sorted=True, return_inverse=True, return_counts=True
    )
    values = features.new_zeros((len(xyz), features.shape[1]))
    values.index_add_(0, inverse, features)
    values /= repeats[:, None]
    # Sorted accumulation avoids input-order roundoff changing FPS tie breaks.
    center = ((xyz.double() * repeats[:, None]).sum(0) / len(coord)).to(coord.dtype)
    chosen = fps_indices(xyz, center, count)
    k = len(chosen)
    # Squared distances avoid cdist's cancellation-prone matrix identity.
    assignment = ((xyz[:, None, :] - xyz[chosen][None, :, :]) ** 2).sum(-1).argmin(1)
    pooled = features.new_zeros((count, features.shape[1]))
    geometry = coord.new_zeros((count, 12))
    mask = torch.arange(count, device=coord.device) < k
    extent = coord.amax(0) - coord.amin(0)
    if anchor_features:
        pooled[:k] = values[chosen]
    for i in range(k):
        local = assignment == i
        if not anchor_features:
            pooled[i] = values[local].mean(0)
        points = xyz[local]
        geometry[i] = torch.cat(
            (points.mean(0), points.amax(0) - points.amin(0), center, extent)
        )
    return pooled, geometry, mask


class PointCloudConditioner(nn.Module):
    """One trainable projector shared by representation and CQ objectives.

    Construct with from_example BEFORE creating an optimizer. Feature width is
    inferred from the real encoder output, not guessed from its stage widths.
    """

    def __init__(self, encoder, feature_dim, hidden_size=2048, token_count=128):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.feature_dim = int(feature_dim)
        self.hidden_size = hidden_size
        self.token_count = token_count
        self.feature_projector = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_size)
        )
        self.coordinate_projector = nn.Sequential(
            nn.Linear(12, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size)
        )

    @classmethod
    def from_example(cls, encoder, example, *, hidden_size=2048, token_count=128):
        with torch.no_grad():
            features, _ = encoder(example)
        return cls(encoder, features.shape[-1], hidden_size, token_count)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def project(self, features, coord):
        if features.shape[-1] != self.feature_dim:
            raise ValueError("encoder output feature width changed")
        pooled, geometry, mask = spatial_reduce(features, coord, self.token_count)
        parameter = self.feature_projector[1].weight
        pooled, geometry = (
            x.to(device=parameter.device, dtype=parameter.dtype)
            for x in (pooled, geometry)
        )
        mask = mask.to(parameter.device)
        embeddings = self.feature_projector(pooled) + self.coordinate_projector(
            geometry
        )
        return embeddings * mask[:, None], mask

    def forward(self, point_clouds):
        outputs, masks = [], []
        parameter = self.feature_projector[1].weight
        for cloud in point_clouds:
            if cloud is None:
                outputs.append(
                    parameter.new_zeros((self.token_count, self.hidden_size))
                )
                masks.append(
                    torch.zeros(
                        self.token_count, dtype=torch.bool, device=parameter.device
                    )
                )
            else:
                with torch.no_grad():
                    features, coord = self.encoder(cloud)
                embedding, mask = self.project(features, coord)
                outputs.append(embedding)
                masks.append(mask)
        return PointTokens(torch.stack(outputs), torch.stack(masks))
