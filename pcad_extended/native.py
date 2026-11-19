"""Reuse canonical Native arrays with their known spatial normalization undone."""

import io, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .geometry import xyz, point, unit
from .normalization import spatial
from .runtime import State, key_dict
from cadquery2crs.runtime import CandidateKey
from cadquery2crs.representation.ir import RefKind

ARRAY_NAMES = ("face_features", "edge_features", "loose_edge_features")


def native_frame(state):
    """Reproduce the validated Native producer's active-prefix normalization."""
    boxes = [
        r["metadata"]["locator"]["bounding_box"]
        for r in state["candidates"]["FACE"]
        if r["key"]["owner"] in state["active_bodies"]
    ]
    if not boxes:
        raise ValueError("native_missing_normalization_bounds")
    lo = np.min([xyz(b["min_point"]) for b in boxes], axis=0)
    hi = np.max([xyz(b["max_point"]) for b in boxes], axis=0)
    c = (lo + hi) / 2
    c *= ~((lo * hi) <= 0)
    radius = float(np.max(np.abs(np.stack((lo - c, hi - c)))))
    if radius <= 0:
        raise ValueError("native_zero_scale")
    return c, 1 / radius


def transform_arrays(arrays, metadata, state, global_transform):
    old_center, old_scale = native_frame(state)
    new_center = np.asarray(global_transform["center"])
    new_scale = global_transform["scale"]
    ratio = new_scale / old_scale
    by_key = {
        (r["key"]["kind"], r["key"]["owner"], r["key"]["local_index"]): r
        for r in state["candidates"]["EDGE"]
    }
    result = {}
    for index, name in enumerate(ARRAY_NAMES):
        a = arrays[name].copy()
        a[..., :3] = ratio * a[..., :3] + (old_center - new_center) * new_scale
        if name == "face_features":
            a[..., 6] /= ratio**2
        else:
            for i, k in enumerate(metadata["keys"][index]):
                geometry = by_key[(k["kind"], k["owner"], k["local_index"])]["geometry"]
                # Old curve sampler leaves line D1 in kernel-mm parameter units.
                factor = new_scale / 1000 if geometry["type"] == "Line3D" else ratio
                a[i, :, 9:12] *= factor
        if not np.isfinite(a).all():
            raise ValueError("nonfinite_native_array")
        result[name] = a
    return result, dict(
        source_center=old_center.tolist(), source_scale=old_scale, ratio=ratio
    )


def sample_curve(g, n=32):
    """Curve CNN samples, preserving every NURBS pole/weight in evaluation."""
    k = g["type"]
    t = np.linspace(0.0, 1.0, n)
    if k == "Line3D":
        a, b = xyz(g["start_point"]), xyz(g["end_point"])
        p = a[None, :] + t[:, None] * (b - a)
        d = np.tile(b - a, (n, 1))
    elif k in ("Arc3D", "Circle3D", "Ellipse3D", "EllipticalArc3D"):
        center = xyz(g["center_point"])
        normal = unit(g["normal"])
        if k == "Arc3D":
            u = unit(g["reference_vector"])
            a = b = g["radius"]
            start = g["start_angle"]
            sweep = g["end_angle"] - start
        elif k == "Circle3D":
            hint = np.eye(3)[np.argmin(np.abs(normal))]
            u = unit(hint - normal * np.dot(hint, normal))
            a = b = g["radius"]
            start = 0
            sweep = 2 * np.pi
        else:
            u = unit(g["major_axis"])
            a = g["major_radius"]
            b = g["minor_radius"]
            start = g.get("start_angle", 0)
            sweep = g.get("end_angle", 2 * np.pi) - start
        v = np.cross(normal, u)
        angles = start + sweep * t
        p = center + np.cos(angles)[:, None] * a * u + np.sin(angles)[:, None] * b * v
        d = sweep * (-np.sin(angles)[:, None] * a * u + np.cos(angles)[:, None] * b * v)
    elif k == "NurbsCurve3D":
        from scipy.interpolate import BSpline

        poles = np.array([xyz(p) for p in g["control_points"]])
        weights = np.asarray(g["weights"])
        knots = np.asarray(g["knots"])
        degree = g["degree"]
        if g["is_periodic"]:
            raise ValueError("unsupported_periodic_reference_sampling")
        spline = BSpline(knots, np.c_[poles * weights[:, None], weights], degree)
        ts = knots[degree] + t * (knots[-degree - 1] - knots[degree])
        hom = spline(ts)
        der = spline(ts, 1)
        p = hom[:, :3] / hom[:, 3:]
        d = (der[:, :3] * hom[:, 3:] - hom[:, :3] * der[:, 3:]) / hom[:, 3:] ** 2
    elif k == "Polyline3D":
        points = np.array([xyz(p) for p in g["points"]])
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        s = np.r_[0, np.cumsum(lengths)]
        if min(lengths) <= 0:
            raise ValueError("degenerate_polyline_segment")
        ts = t * s[-1]
        idx = np.minimum(np.searchsorted(s, ts, side="right") - 1, len(lengths) - 1)
        d = points[idx + 1] - points[idx]
        p = points[idx] + ((ts - s[idx]) / lengths[idx])[:, None] * d
    else:
        raise ValueError("unsupported_reference_geometry:" + k)
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("degenerate_curve_derivative")
    tangent = d / norms
    return np.concatenate((p, tangent, -tangent, d), axis=1).astype("float32")


def transform_curve_samples(samples, transform):
    rotation = np.array([xyz(transform[k]) for k in ("x_axis", "y_axis", "z_axis")]).T
    out = samples.copy()
    out[:, :3] = samples[:, :3] @ rotation.T + xyz(transform["origin"])
    for start in (3, 6, 9):
        out[:, start : start + 3] = samples[:, start : start + 3] @ rotation.T
    return out


def declared_features(document, normalization, step):
    """Committed source profile/ref geometry in the common global frame."""
    c = np.asarray(normalization["global"]["center"])
    s = normalization["global"]["scale"]
    profiles = {}
    references = {}
    for entry in document["sequence"][:step]:
        f = document["features"][entry["feature"]]
        if f["type"] != "Sketch":
            continue
        transform = spatial(f["transform"], c, s)
        for pid, p in f["profiles"].items():
            profiles[pid] = {
                "geometry": spatial(p, np.zeros(3), s),
                "transform": transform,
            }
        for rid, r in f["references"].items():
            references[rid] = spatial(r, c, s)
    return profiles, references


def declared_arrays(profiles, references):
    arrays = {}
    metadata = {"profiles": {}, "references": {}}
    for pid, p in profiles.items():
        loops = []
        for li, l in enumerate(p["geometry"]["loops"]):
            names = []
            for ci, g in enumerate(l["profile_curves"]):
                name = f"{pid}_l{li}_c{ci}"
                arrays[name] = transform_curve_samples(sample_curve(g), p["transform"])
                names.append(name)
            loops.append({"outer": l["is_outer"], "curves": names})
        metadata["profiles"][pid] = {
            "loops": loops,
            "frame": [
                v
                for k in ("origin", "x_axis", "y_axis", "z_axis")
                for v in xyz(p["transform"][k]).tolist()
            ],
        }
    for rid, r in references.items():
        g = r["geometry"]
        typ = g["type"]
        entry = {"type": typ, "roles": r["roles"]}
        if typ == "Point3D":
            entry["parameters"] = xyz(g["point"]).tolist()
        elif typ in ("Plane3D", "PlaneSurface"):
            entry["parameters"] = [
                v for k in ("origin", "normal", "x_axis") for v in xyz(g[k]).tolist()
            ]
        else:
            arrays[rid] = sample_curve(g)
            entry["curve"] = rid
        metadata["references"][rid] = entry
    return arrays, metadata


class FrozenState:
    """Read-only committed Native snapshot with the same slot-bank interface."""

    bank = State.bank
    bind = State.bind

    def __init__(self, data, document, normalization):
        self.data = data
        self.step_index = data["step_index"]
        self.normalization = normalization
        self.global_transform = normalization["global"]
        self.profile_data, self.reference_data = declared_features(
            document, normalization, self.step_index
        )
        self.context = SimpleNamespace(
            profiles=self.profile_data, references=self.reference_data, selections={}
        )

    def candidates(self, kind, include_historical=True):
        name = kind.value
        rows = self.data["candidates"].get(name, [])
        c = np.array(self.normalization["global"]["center"])
        s = self.normalization["global"]["scale"]
        result = []
        for row in rows:
            k = row["key"]
            geometry = row["geometry"]
            if name == "PROFILE":
                geometry = self.profile_data[k["owner"]]["geometry"]
            elif name == "SKETCH_REFERENCE":
                geometry = self.reference_data[k["owner"]]["geometry"]
            else:
                geometry = spatial(geometry, c, s)
            metadata = spatial(row["metadata"], c, s)
            result.append(
                SimpleNamespace(
                    key=CandidateKey(kind, k["owner"], k["local_index"]),
                    geometry=geometry,
                    metadata=metadata,
                )
            )
        return tuple(result)


def sample_owner(shape, body, global_transform, destination):
    """Sample one previously unavailable owner and express it in the global frame."""
    from cadquery2crs.adapters.pointercad.stage2_brep import prepare_native_snapshot

    state = State()
    state.context.bodies[body] = shape
    state.active_bodies = (body,)
    state.body_graph[body] = ("terminal", ())
    state.__post_init__()
    state._bodies = state.context.bodies
    state.to_brep = lambda: SimpleNamespace(shape=shape)
    prepared = prepare_native_snapshot(state)
    norm = prepared["normalization"]
    old_center = np.array(norm.movement)
    old_scale = 1 / norm.scale
    new_center = np.array(global_transform["center"])
    new_scale = global_transform["scale"]
    ratio = new_scale / old_scale
    arrays = {}
    for name in ARRAY_NAMES:
        a = prepared[name].copy()
        a[..., :3] = a[..., :3] * ratio + (old_center - new_center) * new_scale
        if name == "face_features":
            a[..., 6] /= ratio**2
        else:
            keys = prepared[
                "edge_keys" if name == "edge_features" else "loose_edge_keys"
            ]
            from cadquery2crs.representation.ir import RefKind

            for i, k in enumerate(keys):
                c = next(
                    c
                    for c in state.candidates(RefKind.EDGE, include_historical=True)
                    if key_dict(c) == k
                )
                a[i, :, 9:12] *= (
                    new_scale / 1000 if c.geometry["type"] == "Line3D" else ratio
                )
        arrays[name] = a
    metadata = {
        "owner": body,
        "keys": [
            list(prepared[k]) for k in ("face_keys", "edge_keys", "loose_edge_keys")
        ],
        "face_adjacency": list(prepared["face_adjacency"]),
        "production": "sample_missing_terminal_owner_from_certified_step",
    }
    np.savez_compressed(destination.with_suffix(".npz"), **arrays)
    destination.with_suffix(".json").write_text(json.dumps(metadata))
    return metadata
