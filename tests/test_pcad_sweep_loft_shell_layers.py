"""Bounded analytic geometry tests; exact prefixes isolate action execution."""

import math

import pytest
from test_pcad_foundation_layers import MODES, operation, run, sketch
from test_pcad_detail_layers import box
from pcad_extended.representation.geometry_codec import point
from pcad_extended.execution.state import State, key_dict, plain
from pcad_extended.execution.executor import commit
from pcad_extended.execution.lowering import parameter


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "orientation", ["PerpendicularOrientationType", "ParallelOrientationType"]
)
@pytest.mark.parametrize("transition", ["right", "round", "transformed"])
@pytest.mark.parametrize("reverse", [False, True])
def test_straight_sweep(mode, orientation, transition, reverse):
    f, s = sketch()
    start, end = ((0, 0, 1), (0, 0, 0)) if reverse else ((0, 0, 0), (0, 0, 1))
    geometry = dict(type="Line3D", start_point=point(start), end_point=point(end))
    f["references"] = {
        "reference_000001": dict(geometry=geometry, roles=["feature_input"])
    }
    state = commit(f, s, State())
    feature = operation("SweepFeature")
    feature.update(
        path=[
            dict(
                selection="selection_000002",
                source=dict(type="SketchReference", reference="reference_000001"),
                is_opposed_to_entity=reverse,
            )
        ],
        orientation=orientation,
        transition=transition,
    )
    result, _ = run(feature, state, {"selection_000002": dict(geometry=geometry)}, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid() and len(shape.Solids()) == 1
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)
    assert shape.Center().z / 1000 == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "interpolation", ["SmoothLoftInterpolation", "RuledLoftInterpolation"]
)
@pytest.mark.parametrize("sides", [(1, 1), (1, 0.5), (1, 0.75, 0.5)])
def test_loft_sections(mode, interpolation, sides):
    state = State()
    profiles = []
    for i, side in enumerate(sides):
        z = i / (len(sides) - 1)
        f, s = sketch(((1 - side) / 2, (1 - side) / 2, z))
        profile = f["profiles"].pop("profile_000001")
        for curve in profile["loops"][0]["profile_curves"]:
            for name in ("start_point", "end_point"):
                curve[name]["x"] *= side
                curve[name]["y"] *= side
        pid = f"profile_{i + 1:06d}"
        f["profiles"] = {pid: profile}
        profiles.append(pid)
        state = commit(f, s, state)
    feature = operation("LoftFeature")
    feature.pop("profiles")
    feature.update(sections=profiles, interpolation=interpolation)
    result, _ = run(feature, state, {}, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    a, b = sides[0], sides[-1]
    assert shape.isValid() and len(shape.Solids()) == 1
    assert shape.Volume() / 1e9 == pytest.approx((a * a + a * b + b * b) / 3, abs=1e-8)
    assert shape.Center().x / 1000 == pytest.approx(0.5, abs=1e-9)
    assert shape.Center().y / 1000 == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("direction", ["inside", "outside"])
@pytest.mark.parametrize("style", ["Sharp", "Rounded"])
def test_shell_cube(mode, opened, direction, style):
    state = box()
    selections = {}
    bindings = []
    inputs = dict(bodies=[dict(body="body_000001")], faces=[])
    if opened:
        face = next(
            c
            for c in state.bank("FACE")
            if c.geometry["type"] == "PlaneSurface" and c.geometry["normal"]["z"] > 0.99
        )
        selections["selection_000002"] = dict(
            geometry=plain(face.geometry), locator=plain(face.metadata["locator"])
        )
        inputs = dict(
            bodies=[],
            faces=[
                dict(
                    selection="selection_000002",
                    source=dict(type="Body", body="body_000001"),
                )
            ],
        )
        bindings = [
            dict(
                json_path="$.features.feature_test.input_entities.faces[0]",
                execution_candidate=key_dict(face),
            )
        ]
    feature = dict(
        type="ShellFeature",
        input_entities=inputs,
        inside_thickness=parameter(
            0.1 if direction == "inside" else 0, "ShellThickness"
        ),
        outside_thickness=parameter(
            0.1 if direction == "outside" else 0, "ShellThickness"
        ),
        shell_type=style,
        is_tangent_chain=False,
    )
    result, decoded = run(feature, state, selections, mode, bindings=bindings)
    shape = result.context.bodies[result.active_bodies[0]]
    t = decoded[direction + "_thickness"]["value"]
    assert shape.isValid() and len(shape.Solids()) == 1
    if direction == "inside":
        expected = 1 - (1 - 2 * t) ** 2 * (1 - t if opened else 1 - 2 * t)
    elif style == "Sharp":
        expected = (1 + 2 * t) ** 2 * (1 + t if opened else 1 + 2 * t) - 1
    elif not opened:
        expected = 6 * t + 3 * math.pi * t * t + 4 * math.pi * t**3 / 3
    else:
        # Rounded exterior: extruded rounded square plus bottom face/edge/corner offsets.
        expected = 5 * t + 2 * math.pi * t * t + 2 * math.pi * t**3 / 3
    assert shape.Volume() / 1e9 == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "orientation", ["PerpendicularOrientationType", "ParallelOrientationType"]
)
def test_quarter_circle_sweep(mode, orientation):
    f, s = sketch((1.5, -0.5, 0))
    geometry = dict(
        type="Arc3D",
        start_point=point((2, 0, 0)),
        end_point=point((0, 0, 2)),
        mid_point=point((math.sqrt(2), 0, math.sqrt(2))),
        center_point=point((0, 0, 0)),
        radius=2,
        normal=point((0, -1, 0)),
        reference_vector=point((1, 0, 0)),
        start_angle=0,
        end_angle=math.pi / 2,
    )
    f["references"] = {
        "reference_000001": dict(geometry=geometry, roles=["feature_input"])
    }
    state = commit(f, s, State())
    feature = operation("SweepFeature")
    feature.update(
        path=[
            dict(
                selection="selection_000002",
                source=dict(type="SketchReference", reference="reference_000001"),
                is_opposed_to_entity=False,
            )
        ],
        orientation=orientation,
        transition="right",
    )
    result, _ = run(feature, state, {"selection_000002": dict(geometry=geometry)}, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid() and len(shape.Solids()) == 1
    # Unit square swept around radius 2 for pi/2: Pappus volume = pi.
    assert shape.Volume() / 1e9 == pytest.approx(math.pi, abs=1e-8)
    assert shape.Center().x == pytest.approx(shape.Center().z, abs=1e-7)
    assert shape.Center().x > 0


@pytest.mark.parametrize("mode", MODES)
def test_sweep_two_segments_second_reversed(mode):
    f, s = sketch()
    selections = {}
    path = []
    for i, (start, end) in enumerate(
        [((0, 0, 0), (0, 0, 0.5)), ((0, 0, 1), (0, 0, 0.5))]
    ):
        geometry = dict(type="Line3D", start_point=point(start), end_point=point(end))
        rid = f"reference_{i + 1:06d}"
        sid = f"selection_{i + 2:06d}"
        f["references"][rid] = dict(geometry=geometry, roles=["feature_input"])
        selections[sid] = dict(geometry=geometry)
        path.append(
            dict(
                selection=sid,
                source=dict(type="SketchReference", reference=rid),
                is_opposed_to_entity=bool(i),
            )
        )
    state = commit(f, s, State())
    feature = operation("SweepFeature")
    feature.update(
        path=path, orientation="PerpendicularOrientationType", transition="right"
    )
    result, _ = run(feature, state, selections, mode)
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid() and len(shape.Solids()) == 1
    assert shape.Volume() / 1e9 == pytest.approx(1, abs=1e-9)
    assert shape.Center().z / 1000 == pytest.approx(0.5, abs=1e-9)
