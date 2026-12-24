"""One program transform and independent absolute local Sketch normalization."""

from copy import deepcopy
import math
import numpy as np
from pcad_extended.representation.geometry_codec import xyz, point

POINT_FIELDS = {
    "origin",
    "start_point",
    "end_point",
    "center_point",
    "mid_point",
    "point",
    "min_point",
    "max_point",
    "centroid",
    "location",
}
LENGTH_FIELDS = {"radius", "major_radius", "minor_radius", "length"}
ANGLE_ROLES = {
    "RevolveAngle",
    "RotationAngle",
    "RotateAngle",
    "TaperAngle",
    "TwistAngle",
    "Angle",
}


def global_transform(document):
    # Certified per-feature checkpoints cover historical bodies as well as final.
    boxes = [
        f["bounding_box"] for f in document["features"].values() if "bounding_box" in f
    ]
    if not boxes:
        raise ValueError("missing_global_bounds")
    lo = np.min([xyz(b["min_point"]) for b in boxes], axis=0)
    hi = np.max([xyz(b["max_point"]) for b in boxes], axis=0)
    span = float(max(hi - lo))
    if not span > 0:
        raise ValueError("degenerate_global_bounds")
    return {
        "center": ((lo + hi) / 2).tolist(),
        "scale": 2 / span,
        "source_units": "metres",
        "model_units": "dimensionless",
    }


def spatial(value, center, scale, field_name=None):
    if isinstance(value, dict):
        if field_name in POINT_FIELDS and set("xyz") <= set(value):
            return point((xyz(value) - center) * scale)
        if field_name == "vector" and set("xyz") <= set(value):
            return point(xyz(value) * scale)
        if value.get("type") == "ModelParameter":
            out = dict(value)
            role = out["role"]
            if "Angle" not in role:
                out["value"] *= scale
            return out
        if value.get("type") == "NurbsSurface":
            # CRS surfaces use a U-by-V control net, unlike curve pole lists.
            return {
                k: (
                    [[point((xyz(p) - center) * scale) for p in row] for row in v]
                    if k == "control_points"
                    else spatial(v, center, scale, k)
                )
                for k, v in value.items()
            }
        return {k: spatial(v, center, scale, k) for k, v in value.items()}
    if isinstance(value, list):
        if field_name in ("control_points", "points"):
            return [point((xyz(p) - center) * scale) for p in value]
        return [spatial(v, center, scale) for v in value]
    if field_name in LENGTH_FIELDS and isinstance(value, (int, float)):
        return value * scale
    if field_name == "area" and isinstance(value, (int, float)):
        return value * scale**2
    if field_name == "volume" and isinstance(value, (int, float)):
        return value * scale**3
    return value


NORMALIZATION_VERSION = "sketch-arc-bounds-v2"


def circular_arc_bounds(g):
    # Profile coordinates are in the local sketch XY plane. The three CRS
    # points distinguish the swept arc from its complement across the angle cut.
    points = [xyz(g[key])[:2] for key in ("start_point", "mid_point", "end_point")]
    center = xyz(g["center_point"])[:2]
    angles = [math.atan2(y, x) for x, y in (p - center for p in points)]
    start, mid, end = angles
    if (mid - start) % math.tau > (end - start) % math.tau:
        start, end = end, start
    span = (end - start) % math.tau
    radius = g["radius"]
    for angle, offset in (
        (0, (radius, 0)),
        (math.pi / 2, (0, radius)),
        (math.pi, (-radius, 0)),
        (3 * math.pi / 2, (0, -radius)),
    ):
        if (angle - start) % math.tau <= span:
            points.append(center + offset)
    return points


def curve_bounds(g):
    if g["type"] == "Arc3D":
        return circular_arc_bounds(g)
    points = []
    for key in ("start_point", "end_point", "mid_point", "center_point"):
        if key in g:
            points.append(xyz(g[key])[:2])
    points.extend(
        xyz(p)[:2] for key in ("points", "control_points") for p in g.get(key, [])
    )
    if g["type"] in ("Circle3D", "Ellipse3D", "EllipticalArc3D"):
        # Conservative exact circle/ellipse enclosure; local range never clips.
        c = xyz(g["center_point"])[:2]
        if g["type"] == "Circle3D":
            r = np.array([g["radius"]] * 2)
        else:
            u = xyz(g["major_axis"])[:2]
            u = u / np.linalg.norm(u)
            v = np.array([-u[1], u[0]])
            r = np.sqrt((g["major_radius"] * u) ** 2 + (g["minor_radius"] * v) ** 2)
        points.extend([c - r, c + r])
    return points


def normalize(document):
    transform = global_transform(document)
    c = np.asarray(transform["center"])
    s = transform["scale"]
    result = deepcopy(document)
    result["selections"] = spatial(document["selections"], c, s)
    local = {}
    for fid, f in document["features"].items():
        if f["type"] != "Sketch":
            result["features"][fid] = spatial(f, c, s)
            continue
        out = deepcopy(f)
        out["transform"] = spatial(f["transform"], c, s)
        out["references"] = spatial(f["references"], c, s)
        curves = [
            g
            for p in f["profiles"].values()
            for loop in p["loops"]
            for g in loop["profile_curves"]
        ]
        bounds = [p for g in curves for p in curve_bounds(g)]
        if bounds:
            lo = np.min(bounds, axis=0)
            hi = np.max(bounds, axis=0)
            length = float(max(hi - lo))
            if length <= 0:
                raise ValueError("zero_sketch_local_scale")
        else:
            lo = np.zeros(2)
            length = 1 / s
        origin = xyz(out["transform"]["origin"]) + s * (
            lo[0] * xyz(f["transform"]["x_axis"])
            + lo[1] * xyz(f["transform"]["y_axis"])
        )
        out["transform"]["origin"] = point(origin)
        # Source local coordinates are metres, normalized local coordinates unitless.
        out["profiles"] = spatial(f["profiles"], np.array([*lo, 0.0]), 1 / length)
        local[fid] = {
            "offset_source": lo.tolist(),
            "scale_source": length,
            "scale_global": length * s,
        }
        result["features"][fid] = out
    return result, {
        "version": NORMALIZATION_VERSION,
        "global": transform,
        "sketches": local,
    }
