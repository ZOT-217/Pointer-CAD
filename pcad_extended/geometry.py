"""Direct geometry and v1 dominant-axis Sketch CS; no snapping."""

import math
import numpy as np


def xyz(value):
    return (
        np.array([value[k] for k in "xyz"], dtype=float)
        if isinstance(value, dict)
        else np.asarray(value, dtype=float)
    )


def point(value):
    a = [value[k] for k in "xyz"] if isinstance(value, dict) else list(value)
    if len(a) == 2:
        a.append(0.0)
    return dict(zip("xyz", map(float, a)))


def unit(value):
    value = xyz(value)
    length = np.linalg.norm(value)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("degenerate_direction")
    return value / length


def frame(origin, normal, x_axis):
    n = unit(normal)
    u = xyz(x_axis)
    u = unit(u - n * np.dot(u, n))
    return dict(
        origin=point(origin),
        x_axis=point(u),
        y_axis=point(np.cross(n, u)),
        z_axis=point(n),
    )


# Same component order and tangent base as CoordinateSystem.to/from_vector.
CS_AXES = {
    "<xp>": (0, 1, 2, 1),
    "<xn>": (0, 2, 1, -1),
    "<yp>": (1, 2, 0, 1),
    "<yn>": (1, 0, 2, -1),
    "<zp>": (2, 0, 1, 1),
    "<zn>": (2, 1, 0, -1),
}


def cs_basis(plane, direction):
    n = unit(plane["normal"])
    axis, a, b, sign = CS_AXES[direction]
    if abs(n[axis]) < 1e-12:
        raise ValueError("cs_unsolvable_axis")
    if n[axis] * sign < 0:
        n = -n
    u = np.zeros(3)
    u[a] = 1
    u[axis] = -n[a] / n[axis]
    u = unit(u)
    return n, u, np.cross(n, u)


def decode_cs(plane, direction, origin, rotation, scale):
    if scale <= 0:
        raise ValueError("zero_sketch_scale")
    n, u, v = cs_basis(plane, direction)
    axis, a, b, _ = CS_AXES[direction]
    o = np.zeros(3)
    o[a], o[b] = origin
    o[axis] = (np.dot(n, xyz(plane["origin"])) - np.dot(n, o)) / n[axis]
    return frame(o, n, math.cos(rotation) * u + math.sin(rotation) * v)


def encode_cs(plane, transform, scale):
    n = unit(transform["z_axis"])
    axis = int(np.argmax(np.abs(n)))
    tag = f"<{'xyz'[axis]}{'p' if n[axis] > 0 else 'n'}>"
    normal, u, v = cs_basis(plane, tag)
    x = unit(transform["x_axis"])
    if np.linalg.norm(normal - n) > 1e-7:
        raise ValueError("sketch_plane_frame_mismatch")
    theta = math.atan2(np.dot(x, v), np.dot(x, u)) % (2 * math.pi)
    _, a, b, _ = CS_AXES[tag]
    o = xyz(transform["origin"])
    # This contract stores only two origin components; decode_cs derives the
    # third from the reference plane. Reject information loss before emitting
    # supervision, rather than silently projecting an offset Sketch onto it.
    offset = float(np.dot(normal, o - xyz(plane["origin"])))
    if abs(offset) > 1e-10:
        raise ValueError(f"unsupported_variant:Sketch.normal_offset:{offset:.17g}")
    return dict(
        direction=tag,
        origin=[float(o[a]), float(o[b])],
        rotation=theta,
        scale=float(scale),
    )


def plane_geometry(value):
    f = frame(value["origin"], value["normal"], value["x_axis"])
    return {
        "type": "Plane3D",
        "origin": f["origin"],
        "normal": f["z_axis"],
        "x_axis": f["x_axis"],
        "y_axis": f["y_axis"],
    }


def arc_three(start, mid, end):
    a, b, c = map(xyz, (start, mid, end))
    u = b - a
    v = c - a
    cross = np.cross(u, v)
    den = 2 * np.dot(cross, cross)
    if den < 1e-24:
        raise ValueError("collinear_arc")
    center = (
        a
        + (np.dot(u, u) * np.cross(v, cross) + np.dot(v, v) * np.cross(cross, u)) / den
    )
    normal = unit(cross)
    ref = unit(a - center)
    side = np.cross(normal, ref)
    sweep = math.atan2(np.dot(c - center, side), np.dot(c - center, ref)) % (
        2 * math.pi
    )
    return dict(
        type="Arc3D",
        start_point=point(a),
        mid_point=point(b),
        end_point=point(c),
        center_point=point(center),
        radius=float(np.linalg.norm(a - center)),
        normal=point(normal),
        reference_vector=point(ref),
        start_angle=0.0,
        end_angle=sweep,
    )


def curve(tree, dim=3, next_start=None):
    tag = tree["tag"]
    v = tree["value"]
    p = lambda x: xyz(point(x))
    if tag == "<ln>":
        end = v["end"] if dim == 3 else next_start
        if end is None:
            raise ValueError("missing_loop_endpoint")
        if np.linalg.norm(p(v["start"]) - p(end)) < 1e-12:
            raise ValueError("zero_line")
        return dict(type="Line3D", start_point=point(v["start"]), end_point=point(end))
    if tag == "<arc>":
        if dim == 3:
            return arc_three(v["start"], v["mid"], v["end"])
        if next_start is None:
            raise ValueError("missing_loop_endpoint")
        a = p(v["start"])
        b = p(next_start)
        angle = v["sweep"] * (1 if v["winding"] == "<ccw>" else -1)
        if abs(angle) < 1e-12 or abs(angle) >= 2 * math.pi - 1e-12:
            raise ValueError("invalid_arc_sweep")
        d = b - a
        center = (a + b) / 2 + np.array([-d[1], d[0], 0]) / (2 * math.tan(angle / 2))
        radius = a - center
        half = angle / 2
        mid = center + np.array(
            [
                math.cos(half) * radius[0] - math.sin(half) * radius[1],
                math.sin(half) * radius[0] + math.cos(half) * radius[1],
                0,
            ]
        )
        return arc_three(a, mid, b)
    if tag in ("<cir>", "<ell>", "<ear>"):
        normal = unit(v["normal"]) if dim == 3 else np.array([0.0, 0.0, 1.0])
        out = dict(
            type={
                "<cir>": "Circle3D",
                "<ell>": "Ellipse3D",
                "<ear>": "EllipticalArc3D",
            }[tag],
            center_point=point(v["center"]),
            normal=point(normal),
        )
        if tag == "<cir>":
            if v["radius"] <= 0:
                raise ValueError("zero_radius")
            out["radius"] = v["radius"]
            return out
        u = unit(p(v["major_axis"]))
        u = unit(u - normal * np.dot(u, normal))
        w = np.cross(normal, u)
        if not 0 < v["minor_radius"] <= v["major_radius"]:
            raise ValueError("invalid_ellipse_radii")
        out.update(
            major_axis=point(u),
            major_radius=v["major_radius"],
            minor_radius=v["minor_radius"],
        )
        if tag == "<ear>":
            if v["sweep"] <= 0:
                raise ValueError("invalid_elliptic_sweep")
            t0 = v["start_angle"]
            t1 = t0 + v["sweep"]
            center = p(v["center"])

            def at(t):
                return point(
                    center
                    + u * v["major_radius"] * math.cos(t)
                    + w * v["minor_radius"] * math.sin(t)
                )

            out.update(
                start_point=at(t0), end_point=at(t1), start_angle=t0, end_angle=t1
            )
        return out
    if tag == "<pl>":
        if len(v["points"]) < 2:
            raise ValueError("short_polyline")
        return dict(type="Polyline3D", points=[point(p) for p in v["points"]])
    if tag == "<nu>":
        degree = int(v["degree"][4:-1])
        poles = v["poles"]
        knots = v["knots"]["values"]
        weights = (
            [1.0] * len(poles)
            if v["weights"]["tag"] == "<uw>"
            else v["weights"]["value"]["values"]
        )
        if (
            len(poles) < degree + 1
            or len(knots) != len(poles) + degree + 1
            or any(a > b for a, b in zip(knots, knots[1:]))
        ):
            raise ValueError("invalid_nurbs_knots")
        if (
            len(weights) != len(poles)
            or min(weights) <= 0
            or knots[degree] >= knots[-degree - 1]
        ):
            raise ValueError("invalid_nurbs_weights_or_domain")
        from itertools import groupby

        multiplicities = [len(list(g)) for _, g in groupby(knots)]
        if (
            any(m > degree for m in multiplicities[1:-1])
            or max(multiplicities[0], multiplicities[-1]) > degree + 1
        ):
            raise ValueError("invalid_quantized_knot_multiplicity")
        return dict(
            type="NurbsCurve3D",
            degree=degree,
            control_points=[point(p) for p in poles],
            knots=knots,
            weights=weights,
            is_periodic=False,
        )
    raise ValueError("unsupported_curve:" + tag)


def curve_tree(g, dim=3):
    k = g["type"]
    p = lambda field: xyz(g[field])[:dim].tolist()
    if k == "Line3D":
        return tagged(
            "ln",
            start=p("start_point"),
            **({"end": p("end_point")} if dim == 3 else {}),
        )
    if k == "Arc3D":
        if dim == 3:
            return tagged(
                "arc", start=p("start_point"), mid=p("mid_point"), end=p("end_point")
            )
        sweep = float(g["end_angle"]) - float(g["start_angle"])
        sign = float(g["normal"]["z"]) * (1 if sweep >= 0 else -1)
        return tagged(
            "arc",
            start=p("start_point"),
            sweep=abs(sweep),
            winding="<ccw>" if sign > 0 else "<cw>",
        )
    if k in ("Circle3D", "Ellipse3D", "EllipticalArc3D"):
        data = {"center": p("center_point")}
        if dim == 3:
            data["normal"] = p("normal")
        elif abs(abs(g["normal"]["z"]) - 1) > 1e-7:
            raise ValueError("nonplanar_sketch_curve")
        if k == "Circle3D":
            return tagged("cir", **data, radius=g["radius"])
        data.update(
            major_axis=p("major_axis"),
            major_radius=g["major_radius"],
            minor_radius=g["minor_radius"],
        )
        if k == "Ellipse3D":
            return tagged("ell", **data)
        if dim == 2 and g["normal"]["z"] < 0:
            raise ValueError("unsupported_variant:negative_normal_elliptical_arc_2d")
        return tagged(
            "ear",
            **data,
            start_angle=g["start_angle"],
            sweep=g["end_angle"] - g["start_angle"],
        )
    if k == "Polyline3D":
        return tagged("pl", points=[xyz(v)[:dim].tolist() for v in g["points"]])
    if k == "NurbsCurve3D":
        if g["is_periodic"]:
            raise ValueError("unsupported:periodic_nurbs")
        knots = g["knots"]
        span = knots[-1] - knots[0]
        if span <= 0:
            raise ValueError("invalid_nurbs_domain")
        weights = np.asarray(g["weights"])
        weights = weights / max(weights)
        return tagged(
            "nu",
            degree=f"<deg{g['degree']}>",
            poles=[xyz(v)[:dim].tolist() for v in g["control_points"]],
            knots={"values": [(v - knots[0]) / span for v in knots]},
            weights=tagged("uw")
            if np.all(weights == 1)
            else tagged("w", values=weights.tolist()),
        )
    raise ValueError("unsupported:curve:" + k)


def tagged(tag, **value):
    return {"tag": "<" + tag + ">", "value": value}
