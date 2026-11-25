"""Analytic rigid motion, reflection and half-space tests in three paths."""

import math

import numpy as np
import pytest
from test_pcad_foundation_layers import MODES, run
from test_pcad_detail_layers import box
from pcad_extended.representation.geometry_codec import frame, point
from pcad_extended.execution.lowering import parameter


def checked_shapes(result, count):
    assert len(result.active_bodies) == count
    shapes = [result.context.bodies[b] for b in result.active_bodies]
    assert all(s.isValid() and len(s.Solids()) == 1 for s in shapes)
    return shapes


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("vector", [(0, 0, 0), (0.2, -0.3, 0.4), (-0.8, 0.6, -0.2)])
@pytest.mark.parametrize("multiple", [False, True])
def test_translate(mode, vector, multiple):
    state = box()
    if multiple:
        state = box(state, (2, 0, 0))
    f = dict(
        type="TransformFeature",
        input_bodies=[dict(body=b) for b in state.active_bodies],
        transform=dict(type="TranslateTransform", vector=point(vector)),
    )
    result, decoded = run(f, state, {}, mode)
    shapes = checked_shapes(result, 2 if multiple else 1)
    actual = np.array(list(decoded["transform"]["vector"].values()))
    np.testing.assert_allclose(
        actual, vector, atol=0.003 if mode == "quantized" else 1e-12, rtol=0
    )
    for i, s in enumerate(shapes):
        assert s.Volume() / 1e9 == pytest.approx(1, abs=1e-9)
        np.testing.assert_allclose(
            np.array(s.Center().toTuple()) / 1000,
            np.array((0.5 + 2 * i, 0.5, 0.5)) + actual,
            atol=1e-9,
            rtol=0,
        )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("angle", [math.pi / 2, -math.pi / 2, math.pi])
@pytest.mark.parametrize("axis_sign", [1, -1])
def test_rotate_offset_axis(mode, angle, axis_sign):
    f = dict(
        type="TransformFeature",
        input_bodies=[dict(body="body_000001")],
        transform=dict(
            type="RotateTransform",
            axis=dict(
                type="Line3D",
                start_point=point((0.2, -0.1, 0)),
                end_point=point((0.2, -0.1, axis_sign)),
            ),
            angle=parameter(angle, "RotationAngle"),
        ),
    )
    result, decoded = run(f, box(), {}, mode)
    shape = checked_shapes(result, 1)[0]
    # Independent intended Rodrigues rotation, allowing the numeric-bin error.
    pivot = np.array((0.2, -0.1, 0))
    v = np.array((0.5, 0.5, 0.5)) - pivot
    a = angle * axis_sign
    expected = pivot + np.array(
        (
            math.cos(a) * v[0] - math.sin(a) * v[1],
            math.sin(a) * v[0] + math.cos(a) * v[1],
            v[2],
        )
    )
    np.testing.assert_allclose(
        np.array(shape.Center().toTuple()) / 1000,
        expected,
        atol=0.01 if mode == "quantized" else 1e-9,
        rtol=0,
    )
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("normal", [(1, 0, 0), (-1, 0, 0), (1, 1, 0)])
def test_mirror_copy(mode, normal):
    origin = (0.2, -0.1, 0)
    f = dict(
        type="MirrorFeature",
        input_entities=dict(bodies=[dict(body="body_000001")]),
        mirror_plane=frame(origin, normal, (0, 0, 1)),
        is_combine=False,
    )
    result, decoded = run(f, box(), {}, mode)
    original, shape = checked_shapes(result, 2)
    assert original.Volume() / 1e9 == pytest.approx(1, abs=1e-9)
    np.testing.assert_allclose(
        np.array(original.Center().toTuple()) / 1000, [0.5, 0.5, 0.5], atol=1e-9, rtol=0
    )
    n = np.array(normal, dtype=float)
    n /= np.linalg.norm(n)
    center = np.array((0.5, 0.5, 0.5))
    expected = center - 2 * np.dot(center - origin, n) * n
    np.testing.assert_allclose(
        np.array(shape.Center().toTuple()) / 1000,
        expected,
        atol=0.01 if mode == "quantized" else 1e-9,
        rtol=0,
    )
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("plane_x", [0, 0.25])
def test_mirror_combine(mode, plane_x):
    f = dict(
        type="MirrorFeature",
        input_entities=dict(bodies=[dict(body="body_000001")]),
        mirror_plane=frame((plane_x, 0, 0), (1, 0, 0), (0, 1, 0)),
        is_combine=True,
    )
    result, decoded = run(f, box(), {}, mode)
    shape = checked_shapes(result, 1)[0]
    x = decoded["mirror_plane"]["origin"]["x"]
    assert shape.Volume() / 1e9 == pytest.approx(2 - 2 * x, abs=1e-9)
    assert shape.Center().x / 1000 == pytest.approx(x, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("normal", [(0, 0, 1), (0, 0, -1), (1, 1, 0)])
@pytest.mark.parametrize("keep", ["top", "bottom", "all"])
def test_split_halfspace(mode, normal, keep):
    n = np.array(normal, dtype=float)
    n /= np.linalg.norm(n)
    xaxis = (1, 0, 0) if normal[0] == 0 else (0, 0, 1)
    f = dict(
        type="SplitFeature",
        input_body=dict(body="body_000001"),
        split_plane=dict(
            type="Plane3D",
            origin=point((0.5, 0.5, 0.5)),
            normal=point(n),
            x_axis=point(xaxis),
            y_axis=point(np.cross(n, xaxis)),
        ),
        keep_top=keep != "bottom",
        keep_bottom=keep != "top",
    )
    result, _ = run(f, box(), {}, mode)
    shapes = checked_shapes(result, 2 if keep == "all" else 1)
    for s in shapes:
        assert s.Volume() / 1e9 == pytest.approx(
            0.5, abs=0.004 if mode == "quantized" else 1e-9
        )
        signed = float(np.dot(np.array(s.Center().toTuple()) / 1000 - 0.5, n))
        if keep == "top":
            assert signed > 0
        elif keep == "bottom":
            assert signed < 0
    if keep == "all":
        assert sum(s.Volume() for s in shapes) / 1e9 == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("z,top", [(0, True), (1, False), (-1, True)])
def test_split_retains_whole_body(mode, z, top):
    f = dict(
        type="SplitFeature",
        input_body=dict(body="body_000001"),
        split_plane=dict(
            type="Plane3D",
            origin=point((0, 0, z)),
            normal=point((0, 0, 1)),
            x_axis=point((1, 0, 0)),
            y_axis=point((0, 1, 0)),
        ),
        keep_top=top,
        keep_bottom=not top,
    )
    result, _ = run(f, box(), {}, mode)
    shape = checked_shapes(result, 1)[0]
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)
    np.testing.assert_allclose(
        np.array(shape.Center().toTuple()) / 1000, [0.5, 0.5, 0.5], atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("mode", MODES)
def test_mirror_multiple_bodies(mode):
    state = box(box(), (2, 0, 0))
    f = dict(
        type="MirrorFeature",
        input_entities=dict(bodies=[dict(body=b) for b in state.active_bodies]),
        mirror_plane=frame((0, 0, 0), (1, 0, 0), (0, 1, 0)),
        is_combine=False,
    )
    result, _ = run(f, state, {}, mode)
    shapes = checked_shapes(result, 4)
    assert all(s.Volume() / 1e9 == pytest.approx(1, abs=1e-9) for s in shapes)
    assert sorted(s.Center().x / 1000 for s in shapes) == pytest.approx(
        [-2.5, -0.5, 0.5, 2.5], abs=1e-9
    )
