"""v2.2 explicit causal field annotations over the existing CRS geometry reader.
Physical productions are identical to geometry_parser_v02; only numeric field
roles differ. Installed inside the isolated v2.2 CAD worker, never data storage.
"""

import math
from cadquery2crs.representation.geometry_parser_v02 import (
    NurbsCurve3D,
    NurbsSurface,
    Arc3D,
    Circle3D,
    Ellipse3D,
    EllipticalArc3D,
    Line3D,
    Polyline3D,
    Point3D,
    Vector3D,
    CoordinateContext,
    PlaneSurface,
    CylinderSurface,
    ConeSurface,
    EllipticalCylinderSurface,
    EllipticalConeSurface,
    SphereSurface,
    TorusSurface,
    SURFACES,
    _positive,
)


def typed(cursor, role, method="number", marker=None, **kwargs):
    previous = getattr(cursor, "structured_field", None)
    cursor.structured_field = {"role": role}
    try:
        return getattr(cursor, method)(marker, **kwargs)
    finally:
        cursor.structured_field = previous


def knot_array(cursor, count):
    out = []
    for _ in range(count):
        previous = getattr(cursor, "structured_field", None)
        cursor.structured_field = (
            {"role": "knot_step", "previous": out[-1]}
            if out
            else {"role": "knot_initial"}
        )
        try:
            out.append(cursor.number("<sv>"))
        finally:
            cursor.structured_field = previous
    return tuple(out)


def _nurbs_curve(cursor, local):
    degree = typed(cursor, "degree", method="integer", marker="<iv>", minimum=1)
    count = cursor.integer(minimum=degree + 1, count=True)
    points = tuple(
        cursor.local_point("<cp>") if local else cursor.point() for _ in range(count)
    )
    knot_count = cursor.integer(minimum=2, count=True)
    knots = knot_array(cursor, knot_count)
    if any(a > b for a, b in zip(knots, knots[1:])):
        cursor.fail("NURBS knots must be nondecreasing", "semantic_validation")
    weights = tuple(
        _positive(cursor, typed(cursor, "positive_weight", marker="<sv>"), "weight")
        for _ in range(count)
    )
    return NurbsCurve3D(degree, points, knots, weights, cursor.boolean())


def _local_arc(cursor):
    start, end, center = (cursor.local_point() for _ in range(3))
    cursor.expect("<or>")
    sign = -1.0 if cursor.choice(("CW", "CCW")) == "CW" else 1.0
    ax, ay = start.x - center.x, start.y - center.y
    bx, by = end.x - center.x, end.y - center.y
    radius = _positive(cursor, math.hypot(ax, ay), "arc radius")
    sweep = (sign * math.atan2(ax * by - ay * bx, ax * bx + ay * by)) % (2 * math.pi)
    if sweep == 0:
        sweep = 2 * math.pi
    angle = sign * sweep / 2
    mid = Point3D(
        center.x + ax * math.cos(angle) - ay * math.sin(angle),
        center.y + ax * math.sin(angle) + ay * math.cos(angle),
        0.0,
    )
    return Arc3D(
        start,
        end,
        center,
        mid,
        radius,
        Vector3D(0, 0, sign),
        0.0,
        sweep,
        Vector3D(ax / radius, ay / radius, 0),
    )


def _local_ellipse(cursor, arc):
    center = cursor.local_point()
    angle = cursor.number("<av>")
    axis = Vector3D(math.cos(angle), math.sin(angle), 0.0)
    major = _positive(
        cursor, typed(cursor, "positive_length", marker="<lv>"), "major radius"
    )
    minor = _positive(
        cursor, typed(cursor, "positive_length", marker="<lv>"), "minor radius"
    )
    if not arc:
        return Ellipse3D(center, Vector3D(0, 0, 1), axis, major, minor)
    start, end = cursor.number("<av>"), cursor.number("<av>")

    def endpoint(theta):
        u, v = major * math.cos(theta), minor * math.sin(theta)
        return Point3D(
            center.x + u * axis.x - v * axis.y, center.y + u * axis.y + v * axis.x, 0.0
        )

    return EllipticalArc3D(
        endpoint(start),
        endpoint(end),
        center,
        Vector3D(0, 0, 1),
        axis,
        major,
        minor,
        start,
        end,
    )


def parse_geometry_v02(cursor):
    local = cursor.peek() == "<sx>"
    if local:
        cursor.take()
    tag = cursor.peek()
    if tag not in {
        "<line>",
        "<arc>",
        "<circle>",
        "<ellipse>",
        "<earc>",
        "<nurbs>",
        "<polyline>",
    }:
        if local:
            cursor.fail("<sx> must introduce a local curve")
        if tag == "<pt>":
            return cursor.point(), CoordinateContext.WORLD_3D
        if tag == "<vec>":
            return cursor.vector("<vec>"), CoordinateContext.WORLD_3D
        if tag == "<frame>":
            return cursor.frame(), CoordinateContext.WORLD_3D
        if tag == "<plane>":
            return cursor.plane(), CoordinateContext.WORLD_3D
        if tag == "<surf>":
            return _surface(cursor), CoordinateContext.WORLD_3D
        cursor.fail("expected an explicit geometry production")
    if not local:
        cursor.curve = None
    cursor.take()
    if local:
        if tag == "<line>":
            value = Line3D(cursor.local_point(), cursor.local_point())
        elif tag == "<arc>":
            value = _local_arc(cursor)
        elif tag == "<circle>":
            value = Circle3D(
                cursor.local_point(),
                Vector3D(0, 0, 1),
                _positive(
                    cursor, typed(cursor, "positive_length", marker="<lv>"), "radius"
                ),
            )
        elif tag in {"<ellipse>", "<earc>"}:
            value = _local_ellipse(cursor, tag == "<earc>")
        elif tag == "<nurbs>":
            value = _nurbs_curve(cursor, True)
        else:
            count = cursor.integer(minimum=2, count=True)
            value = Polyline3D(tuple(cursor.local_point("<pt>") for _ in range(count)))
        return value, CoordinateContext.SKETCH_LOCAL_2D
    if tag == "<line>":
        value = Line3D(cursor.point(), cursor.point())
    elif tag == "<arc>":
        start, end, center, mid = (cursor.point() for _ in range(4))
        radius = _positive(
            cursor, typed(cursor, "positive_length", marker="<lv>"), "radius"
        )
        normal = cursor.vector()
        a, b = cursor.number("<av>"), cursor.number("<av>")
        value = Arc3D(start, end, center, mid, radius, normal, a, b, cursor.vector())
    elif tag == "<circle>":
        value = Circle3D(
            cursor.point(),
            cursor.vector(),
            _positive(
                cursor, typed(cursor, "positive_length", marker="<lv>"), "radius"
            ),
        )
    elif tag == "<ellipse>":
        value = Ellipse3D(
            cursor.point(),
            cursor.vector(),
            cursor.vector(),
            _positive(
                cursor, typed(cursor, "positive_length", marker="<lv>"), "major radius"
            ),
            _positive(
                cursor, typed(cursor, "positive_length", marker="<lv>"), "minor radius"
            ),
        )
    elif tag == "<earc>":
        start, end, center = (cursor.point() for _ in range(3))
        normal, axis = cursor.vector(), cursor.vector()
        major, minor = (
            _positive(cursor, typed(cursor, "positive_length", marker="<lv>"), "radius")
            for _ in range(2)
        )
        value = EllipticalArc3D(
            start,
            end,
            center,
            normal,
            axis,
            major,
            minor,
            cursor.number("<av>"),
            cursor.number("<av>"),
        )
    elif tag == "<nurbs>":
        value = _nurbs_curve(cursor, False)
    else:
        count = cursor.integer(minimum=2, count=True)
        value = Polyline3D(tuple(cursor.point() for _ in range(count)))
    return value, CoordinateContext.WORLD_3D


def _surface(cursor):
    cursor.expect("<surf>")
    kind = cursor.choice(SURFACES)
    if kind == "PlaneSurface":
        return PlaneSurface(
            cursor.point(), cursor.vector(), cursor.vector(), cursor.vector()
        )
    if kind == "CylinderSurface":
        return CylinderSurface(
            cursor.point(),
            cursor.vector(),
            _positive(
                cursor, typed(cursor, "positive_length", marker="<lv>"), "radius"
            ),
            cursor.vector(),
        )
    if kind == "ConeSurface":
        return ConeSurface(
            cursor.point(),
            cursor.vector(),
            cursor.number("<av>"),
            cursor.number("<lv>"),
            cursor.vector(),
        )
    if kind in {"EllipticalCylinderSurface", "EllipticalConeSurface"}:
        origin, axis, major_axis = cursor.point(), cursor.vector(), cursor.vector()
        major, minor = (
            _positive(cursor, typed(cursor, "positive_length", marker="<lv>"), "radius")
            for _ in range(2)
        )
        if kind == "EllipticalCylinderSurface":
            return EllipticalCylinderSurface(origin, axis, major_axis, major, minor)
        return EllipticalConeSurface(
            origin, axis, major_axis, major, minor, cursor.number("<av>")
        )
    if kind == "SphereSurface":
        return SphereSurface(
            cursor.point(),
            _positive(
                cursor, typed(cursor, "positive_length", marker="<lv>"), "radius"
            ),
            cursor.vector(),
            cursor.vector(),
        )
    if kind == "TorusSurface":
        center, axis = cursor.point(), cursor.vector()
        major, minor = (
            _positive(cursor, typed(cursor, "positive_length", marker="<lv>"), "radius")
            for _ in range(2)
        )
        return TorusSurface(center, axis, major, minor, cursor.vector())
    u_degree, v_degree = (
        typed(cursor, "degree", method="integer", marker="<iv>", minimum=1),
        typed(cursor, "degree", method="integer", marker="<iv>", minimum=1),
    )
    rows, cols = (
        cursor.integer(minimum=u_degree + 1, count=True),
        cursor.integer(minimum=v_degree + 1, count=True),
    )
    if (
        not getattr(cursor, "incremental", False)
        and rows * cols > len(cursor.tokens) - cursor.position
    ):
        cursor.fail("NURBS grid exceeds the remaining stream")
    points = tuple(tuple(cursor.point() for _ in range(cols)) for _ in range(rows))
    u_count = cursor.integer(minimum=2, count=True)
    u_knots = knot_array(cursor, u_count)
    v_count = cursor.integer(minimum=2, count=True)
    v_knots = knot_array(cursor, v_count)
    if any(a > b for knots in (u_knots, v_knots) for a, b in zip(knots, knots[1:])):
        cursor.fail("NURBS knots must be nondecreasing", "semantic_validation")
    weights = tuple(
        tuple(
            _positive(cursor, typed(cursor, "positive_weight", marker="<sv>"), "weight")
            for _ in range(cols)
        )
        for _ in range(rows)
    )
    return NurbsSurface(
        u_degree,
        v_degree,
        points,
        u_knots,
        v_knots,
        weights,
        cursor.boolean(),
        cursor.boolean(),
    )


def install_geometry_reader():
    from cadquery2crs.representation import parser_v02, parser_v03

    parser_v02.parse_geometry_v02 = parse_geometry_v02
    parser_v03.parse_geometry_v02 = parse_geometry_v02
