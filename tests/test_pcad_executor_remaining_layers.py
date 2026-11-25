"""Bounded final checks: extrusion variants, 3D rotation, analytic curves."""

import itertools
import math

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve

from cadquery2crs.crs.geometry.curves import model_edge
from pcad_extended.representation.geometry_codec import point, xyz
from pcad_extended.execution.state import State
from pcad_extended.execution.executor import commit
from pcad_extended.execution.lowering import parameter
from test_pcad_detail_layers import box
from test_pcad_foundation_layers import MODES, extent, operation, run, sketch


def inset_profile(state, origin=(0.25, 0.25, 0.5), width=0.5):
    f, selections = sketch(origin)
    profile = f["profiles"].pop("profile_000001")
    for curve in profile["loops"][0]["profile_curves"]:
        for name in ("start_point", "end_point"):
            for axis in ("x", "y"):
                curve[name][axis] *= width
    f["profiles"] = {"profile_000002": profile}
    return commit(f, selections, state)


def extrusion(kind):
    f = operation("ExtrudeFeature")
    f.update(
        profiles=["profile_000002"],
        operation=kind + "FeatureOperation",
        participant_bodies=[dict(body="body_000001")],
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
    )
    return f


def only_shape(state):
    assert len(state.active_bodies) == 1
    shape = state.context.bodies[state.active_bodies[0]]
    assert shape.isValid() and len(shape.Solids()) == 1
    return shape


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "direction",
    ["PositiveExtentDirection", "NegativeExtentDirection", "BothExtentDirections"],
)
@pytest.mark.parametrize("offset", [0.0, 0.1])
def test_through_all_cut_direction(mode, direction, offset):
    state = inset_profile(box())
    f = extrusion("Cut")
    if offset:
        f["start_extent"] = dict(
            type="OffsetStartDefinition", offset=parameter(offset, "Offset")
        )
    f["extent_one"] = dict(
        type="ThroughAllExtentDefinition",
        direction=direction,
        taper_angle=parameter(0, "TaperAngle"),
    )
    result, decoded = run(f, state, {}, mode)
    shape = only_shape(result)
    z = 0.5 + decoded["start_extent"].get("offset", {}).get("value", 0)
    lo, hi = {
        "PositiveExtentDirection": (z, 1),
        "NegativeExtentDirection": (0, z),
        "BothExtentDirections": (0, 1),
    }[direction]
    removed = 0.25 * (hi - lo)
    assert shape.Volume() / 1e9 == pytest.approx(1 - removed, abs=1e-9)
    assert shape.Center().z / 1000 == pytest.approx(
        (0.5 - removed * (lo + hi) / 2) / (1 - removed), abs=1e-9
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["Join", "Cut"])
def test_finite_extrude_body_operation(mode, kind):
    state = inset_profile(box())
    f = extrusion(kind)
    f["extent_one"] = extent(1 if kind == "Join" else 0.25)
    result, decoded = run(f, state, {}, mode)
    shape = only_shape(result)
    distance = decoded["extent_one"]["distance"]["value"]
    delta = 0.25 * (distance - 0.5) if kind == "Join" else -0.25 * distance
    assert shape.Volume() / 1e9 == pytest.approx(1 + delta, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("direction", [(1, 2, 3), (-2, 1, -3)])
@pytest.mark.parametrize("angle", [math.pi / 2, -math.pi / 3, math.pi])
def test_rotation_arbitrary_axis_vertices(mode, direction, angle):
    origin = np.array([0.2, -0.1, 0.3])
    unit = np.array(direction, dtype=float) / np.linalg.norm(direction)
    f = dict(
        type="TransformFeature",
        input_bodies=[dict(body="body_000001")],
        transform=dict(
            type="RotateTransform",
            axis=dict(
                type="Line3D", start_point=point(origin), end_point=point(origin + unit)
            ),
            angle=parameter(angle, "RotationAngle"),
        ),
    )
    result, decoded = run(f, box(), {}, mode)
    t = decoded["transform"]
    pivot = xyz(t["axis"]["start_point"])
    n = xyz(t["axis"]["end_point"]) - pivot
    n /= np.linalg.norm(n)
    a = t["angle"]["value"]
    vertices = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    v = vertices - pivot
    expected = (
        pivot
        + v * math.cos(a)
        + np.cross(n, v) * math.sin(a)
        + np.outer(v @ n, n) * (1 - math.cos(a))
    )
    shape = only_shape(result)
    actual = np.array([v.toTuple() for v in shape.Vertices()]) / 1000
    assert len(actual) == 8
    for p in expected:
        assert np.min(np.linalg.norm(actual - p, axis=1)) < 1e-8
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["Circle3D", "Ellipse3D"])
def test_closed_curve_profile_area(mode, kind):
    f, selections = sketch()
    curve = dict(type=kind, center_point=point((0.5, 0.5, 0)), normal=point((0, 0, 1)))
    if kind == "Circle3D":
        curve["radius"] = 0.3
    else:
        curve.update(major_radius=0.4, minor_radius=0.2, major_axis=point((1, 0, 0)))
    f["profiles"]["profile_000001"]["loops"][0]["profile_curves"] = [curve]
    state, decoded = run(f, State(), selections, mode)
    c = decoded["profiles"]["profile_000001"]["loops"][0]["profile_curves"][0]
    area = math.pi * (
        c["radius"] ** 2
        if kind == "Circle3D"
        else c["major_radius"] * c["minor_radius"]
    )
    ex = operation("ExtrudeFeature")
    ex.update(
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(1),
    )
    shape = only_shape(commit(ex, {}, state))
    assert shape.Volume() / 1e9 == pytest.approx(area, abs=1e-9)
    np.testing.assert_allclose(
        np.array(shape.Center().toTuple())[:2] / 1000,
        xyz(c["center_point"])[:2],
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("degree", range(1, 8))
@pytest.mark.parametrize("weighted", [False, True])
def test_nurbs_reference_bernstein_geometry(mode, degree, weighted):
    f, selections = sketch()
    poles = [
        (i / degree, 0.1 + 0.3 * (i % 2), 0.2 * (i % 3)) for i in range(degree + 1)
    ]
    weights = [(0.5 if i % 2 else 1.0) if weighted else 1.0 for i in range(degree + 1)]
    curve = dict(
        type="NurbsCurve3D",
        degree=degree,
        control_points=[point(p) for p in poles],
        weights=weights,
        knots=[0.0] * (degree + 1) + [1.0] * (degree + 1),
        is_periodic=False,
    )
    f["references"] = {
        "reference_000001": dict(geometry=curve, roles=["feature_input"])
    }
    _, decoded = run(f, State(), selections, mode)
    g = decoded["references"]["reference_000001"]["geometry"]
    assert g["degree"] == degree
    np.testing.assert_allclose(
        [xyz(p) for p in g["control_points"]],
        poles,
        atol=0.002 if mode == "quantized" else 1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        g["weights"],
        weights,
        atol=0.001 if mode == "quantized" else 1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(g["knots"], curve["knots"], atol=1e-12, rtol=0)
    edge = model_edge(g)
    adaptor = BRepAdaptor_Curve(edge.wrapped)
    cp = np.array([xyz(p) for p in g["control_points"]])
    w = np.array(g["weights"])
    for u in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0):
        basis = (
            np.array(
                [
                    math.comb(degree, i) * u**i * (1 - u) ** (degree - i)
                    for i in range(degree + 1)
                ]
            )
            * w
        )
        expected = basis @ cp / basis.sum()
        p = adaptor.Value(u)
        np.testing.assert_allclose(
            np.array([p.X(), p.Y(), p.Z()]) / 1000, expected, atol=1e-9, rtol=0
        )
    assert edge.isValid() and edge.Length() > 0


@pytest.mark.parametrize("mode", MODES)
def test_nurbs_closed_profile_extrusion(mode):
    f, selections = sketch()
    curve = dict(
        type="NurbsCurve3D",
        degree=2,
        control_points=[point(p) for p in [(0, 0, 0), (0.5, 1, 0), (1, 0, 0)]],
        weights=[1.0, 1.0, 1.0],
        knots=[0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        is_periodic=False,
    )
    closing = dict(
        type="Line3D", start_point=point((1, 0, 0)), end_point=point((0, 0, 0))
    )
    f["profiles"]["profile_000001"]["loops"][0]["profile_curves"] = [curve, closing]
    state, decoded = run(f, State(), selections, mode)
    c = decoded["profiles"]["profile_000001"]["loops"][0]["profile_curves"][0]
    a, b, c = [xyz(p) for p in c["control_points"]]
    # Quadratic Bezier plus endpoint chord encloses 2/3 of its control triangle.
    area = np.linalg.norm(np.cross(b - a, c - a)) / 3
    ex = operation("ExtrudeFeature")
    ex.update(
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(1),
    )
    shape = only_shape(commit(ex, {}, state))
    assert shape.Volume() / 1e9 == pytest.approx(area, abs=1e-9)
    assert area == pytest.approx(1 / 3, abs=0.002 if mode == "quantized" else 1e-12)
