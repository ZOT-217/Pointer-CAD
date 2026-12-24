"""Spatial descriptors use the existing Native samples in the common model frame."""

import torch
from torch import nn
from torch.nn import functional as F


def curve_attributes(samples):
    points = samples[..., :3]
    chord = points[:, -1] - points[:, 0]
    closed = chord.norm(dim=-1, keepdim=True) < 1e-6
    center = (points.sum(1) - closed * points[:, 0]) / (
        points.shape[1] - closed.float()
    )
    span = points.amax(1) - points.amin(1)
    direction = F.normalize(chord, dim=-1).abs().masked_fill(closed, 0)
    length = points.diff(dim=1).norm(dim=-1).sum(1, keepdim=True)
    return torch.cat([center, span, direction, length, closed.float()], -1)


def body_attributes(faces, edges, loose):
    samples = faces.flatten(1, 2)
    mask = samples[..., 7:8] > 0
    # A very thin trimmed patch may have no valid UV nodes. Avoid an infinite box.
    valid = mask | ~mask.any(1, keepdim=True)
    points = samples[..., :3]
    normal = samples[..., 3:6]
    n = valid.sum(1)
    center = (points * valid).sum(1) / n
    low = points.masked_fill(~valid, torch.inf).amin(1)
    high = points.masked_fill(~valid, -torch.inf).amax(1)
    lo, hi = low.amin(0), high.amax(0)
    all_edges = (
        torch.cat([a for a in (edges, loose) if len(a)], 0)
        if len(edges) + len(loose)
        else None
    )
    if all_edges is not None:
        lo = torch.minimum(lo, all_edges[..., :3].amin((0, 1)))
        hi = torch.maximum(hi, all_edges[..., :3].amax((0, 1)))
    origin = (lo + hi) * 0.5
    size = (hi - lo).amax().clamp_min(1e-7)
    mean = (normal * valid).sum(1) / n
    spread = (((normal - mean[:, None]).square() * valid).sum(1) / n).sqrt()
    face = torch.cat(
        [
            center,
            high - low,
            (center - origin) / size,
            mean,
            spread,
            mask.float().mean(1),
        ],
        -1,
    )
    counts = faces.new_tensor([len(faces), len(edges) + len(loose), len(loose)]).log1p()
    body = torch.cat([origin, hi - lo, counts])[None]
    edge = None
    if all_edges is not None:
        attrs = curve_attributes(all_edges)
        independent = torch.arange(len(attrs), device=attrs.device)[:, None] >= len(
            edges
        )
        edge = torch.cat(
            [attrs, (attrs[:, :3] - origin) / size, independent.float()], -1
        )
    return face, edge, body


REFERENCE_TYPES = (
    "Point3D",
    "Plane3D",
    "PlaneSurface",
    "Line3D",
    "Arc3D",
    "Circle3D",
    "Ellipse3D",
    "EllipticalArc3D",
    "NurbsCurve3D",
    "Polyline3D",
)


class SpatialFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleDict(
            {
                kind: nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 64))
                for kind, width in {
                    "FACE": 16,
                    "EDGE": 15,
                    "BODY": 9,
                    "PROFILE": 25,
                    "SKETCH_REFERENCE": 12,
                }.items()
            }
        )
        self.reference_type = nn.Embedding(len(REFERENCE_TYPES) + 1, 128)
        self.fuse = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 128))
        self.contours = nn.Linear(256, 128)

    def forward(self, kind, learned, attributes):
        spatial = self.encoders[kind](attributes.float())
        return learned + self.fuse(torch.cat((learned, spatial), -1))

    def profile(self, loops, profile, points):
        outer = loops[0]
        inner = (
            torch.stack(loops[1:]).mean(0)
            if len(loops) > 1
            else torch.zeros_like(outer)
        )
        combined = self.contours(torch.cat((outer, inner)))
        frame = points.new_tensor(profile["frame"])
        xy = (points - frame[:3]) @ frame[3:9].reshape(2, 3).T
        polygons = profile["loops"]
        counts = points.new_tensor(
            [
                len(polygons[0]["curves"]),
                len(polygons) - 1,
                sum(len(loop["curves"]) for loop in polygons[1:]),
            ]
        ).log1p()
        attrs = torch.cat(
            [
                points.mean(0),
                points.amax(0) - points.amin(0),
                xy.mean(0),
                xy.amax(0) - xy.amin(0),
                counts,
                frame,
            ]
        )
        return self("PROFILE", combined, attrs)

    def reference(self, reference, embedding, attrs):
        kind = reference["type"]
        index = (
            REFERENCE_TYPES.index(kind)
            if kind in REFERENCE_TYPES
            else len(REFERENCE_TYPES)
        )
        return self(
            "SKETCH_REFERENCE",
            embedding + self.reference_type.weight[index],
            F.pad(attrs, (0, 12 - len(attrs))),
        )
