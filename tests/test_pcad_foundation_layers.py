"""Independent CRS fixtures → Encoder → grammar → Lowerer → kernel.

Direct, exact-codec and quantized paths share an exact prefix; analytic volume
and centroid oracles check geometry, not merely successful execution.
"""

from copy import deepcopy
import math
from unittest.mock import patch

import numpy as np
import pytest
from pcad_extended.representation import grammar as g
from pcad_extended.representation.encoder import Encoder
from pcad_extended.representation.geometry_codec import frame, point
from pcad_extended.execution.state import State, key_dict
from pcad_extended.execution.lowering import Lowerer, parameter
from pcad_extended.execution.executor import commit

MODES = ("direct", "exact", "quantized")


def sketch(origin=(0, 0, 0), normal=(0, 0, 1), x_axis=(1, 0, 0)):
    vertices = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    f = dict(
        type="Sketch",
        transform=frame(origin, normal, x_axis),
        reference_plane=dict(
            selection="selection_000001", source=dict(type="ResolvedGeometry")
        ),
        profiles={
            "profile_000001": dict(
                loops=[
                    dict(
                        id="loop_000001",
                        is_outer=True,
                        profile_curves=[
                            dict(
                                type="Line3D", start_point=point(a), end_point=point(b)
                            )
                            for a, b in zip(vertices, vertices[1:] + vertices[:1])
                        ],
                    )
                ],
                properties={},
            )
        },
        references={},
    )
    selections = {
        "selection_000001": dict(
            geometry=dict(
                type="PlaneSurface",
                origin=point(origin),
                normal=point(normal),
                x_axis=point(x_axis),
            )
        )
    }
    return f, selections


def run(feature, state, selections, mode, fid="feature_test", bindings=()):
    if mode == "direct":
        return commit(deepcopy(feature), selections, state), feature
    document = dict(features={fid: feature}, selections=selections)
    norm = dict(sketches={fid: dict(scale_global=1)})
    encoder = Encoder(document, norm, dict(selections=list(bindings)))
    tree = encoder.action(fid)
    if mode == "exact":
        with (
            patch.object(g, "quantize", lambda x, slot: float(x)),
            patch.object(g, "dequantize", lambda x, slot: float(x)),
        ):
            tokens, pointers = [], {}
            g.emit(g.N("Action"), tree, tokens, pointers)
            tokens.append("<es>")
            parsed, _ = g.parse(tokens, pointers, bind=state.bind)
    else:
        payload, _ = g.encode(tree)
        parsed, _ = g.parse(
            g.tokens_from_ids(payload["value_ids"]),
            g.pointer_selections(payload["value_ids"], payload["pointer_values"]),
            bind=state.bind,
        )
    lower = Lowerer(state)
    decoded = lower.action(parsed)
    return commit(decoded, lower.selections, state), decoded


def prefix(revolve=False):
    f, s = sketch(
        origin=(0.5, 0, 0) if revolve else (0, 0, 0),
        normal=(0, -1, 0) if revolve else (0, 0, 1),
    )
    return commit(f, s, State())


def operation(kind):
    return dict(
        type=kind,
        profiles=["profile_000001"],
        operation="NewBodyFeatureOperation",
        participant_bodies=[],
        cleanup="UnifySameDomain",
    )


def extent(distance, direction=None):
    out = dict(
        type="DistanceExtentDefinition",
        distance=parameter(distance, "AlongDistance"),
        taper_angle=parameter(0, "TaperAngle"),
    )
    if direction:
        out["direction"] = direction
    return out


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("normal", [(0, 0, 1), (0, 0, -1), (0, 1, 0), (1, 2, 3)])
def test_sketch_direct_plane(mode, normal):
    f, s = sketch((0.1, -0.2, 0.3), normal, (1, 0, 0))
    # Store a unit source plane, as required by canonical CRS.
    s["selection_000001"]["geometry"]["normal"] = f["transform"]["z_axis"]
    after, decoded = run(f, State(), s, mode)
    assert len(after.context.profiles) == 1
    expected = np.array(list(f["transform"]["origin"].values()))
    actual = np.array(list(decoded["transform"]["origin"].values()))
    np.testing.assert_allclose(
        actual, expected, atol=0.002 if mode == "quantized" else 1e-12, rtol=0
    )
    basis = np.array(
        [list(decoded["transform"][k].values()) for k in ("x_axis", "y_axis", "z_axis")]
    )
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "case", ["positive", "negative", "offset", "symmetric", "two_sides"]
)
def test_extrude_extent_and_direction(mode, case):
    f = operation("ExtrudeFeature")
    f.update(
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(0.4),
    )
    lo, hi = 0, 0.4
    if case == "negative":
        f["extent_one"] = extent(0.4, "NegativeExtentDirection")
        lo, hi = -0.4, 0
    if case == "offset":
        f["start_extent"] = dict(
            type="OffsetStartDefinition", offset=parameter(0.2, "StartOffset")
        )
        lo, hi = 0.2, 0.6
    if case == "symmetric":
        f["extent_type"] = "SymmetricFeatureExtentType"
        lo, hi = -0.2, 0.2
    if case == "two_sides":
        f.update(extent_type="TwoSidesFeatureExtentType", extent_two=extent(0.2))
        lo, hi = -0.2, 0.4
    result, _ = run(f, prefix(), {}, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    box = shape.BoundingBox()
    assert shape.isValid()
    tol = 0.004 if mode == "quantized" else 1e-9
    assert box.zmin / 1000 == pytest.approx(lo, abs=tol)
    assert box.zmax / 1000 == pytest.approx(hi, abs=tol)
    assert shape.Volume() / 1e9 == pytest.approx(hi - lo, abs=tol)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "angle", [math.pi / 2, -math.pi / 2, math.pi, -math.pi, 2 * math.pi, -2 * math.pi]
)
def test_revolve_angle_and_direction(mode, angle):
    state = prefix(True)
    f = operation("RevolveFeature")
    f.update(
        extent_type="OneSideFeatureExtentType",
        extent_one=dict(
            type="AngleExtentDefinition", angle=parameter(angle, "RevolveAngle")
        ),
        axis=dict(selection="selection_000002", source=dict(type="ResolvedGeometry")),
    )
    selections = {
        "selection_000002": dict(
            geometry=dict(
                type="Line3D", start_point=point((0, 0, 0)), end_point=point((0, 0, 1))
            )
        )
    }
    result, decoded = run(f, state, selections, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    actual_angle = decoded["extent_one"]["angle"]["value"]
    assert shape.isValid()
    # Annular sector: inner radius .5, outer 1.5, height 1.
    assert shape.Volume() / 1e9 == pytest.approx(abs(actual_angle), rel=1e-8)
    assert abs(actual_angle - angle) <= (0.007 if mode == "quantized" else 1e-12)
    if abs(angle) < 2 * math.pi:
        assert shape.Center().y * angle < 0  # CRS positive angle is clockwise.


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("offset", [0, -0.1, 0.1])
def test_face_sketch_offset_on_current_entity(mode, offset):
    base = prefix()
    f = operation("ExtrudeFeature")
    f.update(
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(0.4),
    )
    base = commit(f, {}, base)
    face = next(
        c
        for c in base.bank("FACE")
        if c.geometry["type"] == "PlaneSurface" and c.geometry["normal"]["z"] > 0.99
    )
    f, s = sketch((0.1, 0.2, 0.4 + offset))
    f["profiles"] = {}
    f["reference_plane"]["source"] = dict(type="Body", body="body_000001")
    from pcad_extended.execution.state import plain

    s["selection_000001"]["geometry"] = plain(face.geometry)
    s["selection_000001"]["locator"] = plain(face.metadata["locator"])
    binding = dict(
        json_path="$.features.feature_test.reference_plane",
        execution_candidate=key_dict(face),
    )
    result, decoded = run(f, base, s, mode, bindings=[binding])
    assert decoded["transform"]["origin"]["z"] == pytest.approx(
        0.4 + offset, abs=0.004 if mode == "quantized" else 1e-12
    )
    assert len(result.context.sketches) == 2


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "case", ["symmetric", "two_sides", "reversed_second", "reversed_axis"]
)
def test_revolve_extent_and_axis(mode, case):
    state = prefix(True)
    f = operation("RevolveFeature")
    f.update(
        extent_type="OneSideFeatureExtentType",
        extent_one=dict(
            type="AngleExtentDefinition", angle=parameter(math.pi / 2, "RevolveAngle")
        ),
        axis=dict(selection="selection_000002", source=dict(type="ResolvedGeometry")),
    )
    if case == "symmetric":
        f["extent_type"] = "SymmetricFeatureExtentType"
    elif case in ("two_sides", "reversed_second"):
        f["extent_type"] = "TwoSidesFeatureExtentType"
        f["extent_two"] = dict(
            type="AngleExtentDefinition",
            angle=parameter(
                -math.pi / 4 if case == "reversed_second" else math.pi / 4,
                "RevolveAngle",
            ),
        )
    end = (0, 0, -1) if case == "reversed_axis" else (0, 0, 1)
    selections = {
        "selection_000002": dict(
            geometry=dict(
                type="Line3D", start_point=point((0, 0, 0)), end_point=point(end)
            )
        )
    }
    result, decoded = run(f, state, selections, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    a = decoded["extent_one"]["angle"]["value"]
    expected_angle = (
        2 * a
        if case == "symmetric"
        else a + decoded["extent_two"]["angle"]["value"]
        if case in ("two_sides", "reversed_second")
        else a
    )
    assert shape.isValid()
    assert shape.Volume() / 1e9 == pytest.approx(expected_angle, rel=1e-8)
    if case == "reversed_axis":
        assert shape.Center().y > 0
    elif case == "symmetric":
        assert shape.Center().y == pytest.approx(0, abs=1e-8)
    else:
        assert shape.Center().y < 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axis_sign", [1, -1])
@pytest.mark.parametrize(
    "angles", [(90, 45), (-90, -45), (90, -45), (90, 90), (90, 0), (0, 45)]
)
def test_two_sided_revolve_geometry(mode, axis_sign, angles):
    f = operation("RevolveFeature")
    f.update(
        extent_type="TwoSidesFeatureExtentType",
        extent_one=dict(
            type="AngleExtentDefinition",
            angle=parameter(math.radians(angles[0]), "RevolveAngle"),
        ),
        extent_two=dict(
            type="AngleExtentDefinition",
            angle=parameter(math.radians(angles[1]), "RevolveAngle"),
        ),
        axis=dict(selection="selection_000002", source=dict(type="ResolvedGeometry")),
    )
    selections = {
        "selection_000002": dict(
            geometry=dict(
                type="Line3D",
                start_point=point((0, 0, 0)),
                end_point=point((0, 0, axis_sign)),
            )
        )
    }
    result, decoded = run(f, prefix(True), selections, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    a = decoded["extent_one"]["angle"]["value"]
    b = decoded["extent_two"]["angle"]["value"]
    assert len(shape.Solids()) == 1
    assert shape.isValid()
    # Annular sector (.5 to 1.5, height 1): volume equals angle in radians.
    expected_sweep = math.radians(abs(sum(angles)))
    assert shape.Volume() / 1e9 == pytest.approx(
        expected_sweep, abs=0.014 if mode == "quantized" else 1e-9
    )
    assert shape.Volume() / 1e9 == pytest.approx(abs(a + b), rel=1e-8)
    # Independent placement oracle: midpoint between -first and +second.
    center = shape.Center()
    expected_midpoint = axis_sign * math.radians((angles[1] - angles[0]) / 2)
    assert math.atan2(center.y, center.x) == pytest.approx(
        expected_midpoint, abs=0.007 if mode == "quantized" else 1e-9
    )
