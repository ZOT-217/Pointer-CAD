"""Zero decoded parameters are handled before OCC, without numeric snapping."""

from copy import deepcopy
import math
from unittest.mock import patch

import pytest
from cadquery2crs.crs.errors import CRSValidationError
from test_pcad_foundation_layers import MODES, extent, operation, prefix, run
from test_pcad_detail_layers import box
from pcad_extended.execution.lowering import parameter
from pcad_extended.execution.state import plain, key_dict


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("offset", [0, 0.2])
def test_zero_twist_matches_straight(mode, negative, offset):
    f = operation("ExtrudeFeature")
    f.update(
        start_extent=dict(
            type="OffsetStartDefinition", offset=parameter(offset, "StartOffset")
        ),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(
            0.4, "NegativeExtentDirection" if negative else "PositiveExtentDirection"
        ),
    )
    state = prefix()
    straight, _ = run(f, state, {}, mode)
    f["twist_angle"] = parameter(0, "TwistAngle")
    with patch(
        "cadquery.Solid.extrudeLinearWithRotation",
        side_effect=AssertionError("zero twist entered rotating kernel"),
    ):
        result, decoded = run(f, state, {}, mode)
    a = straight.context.bodies[straight.active_bodies[0]]
    b = result.context.bodies[result.active_bodies[0]]
    assert decoded["twist_angle"]["value"] == 0
    assert b.isValid()
    assert a.Volume() == pytest.approx(b.Volume(), rel=1e-10)
    assert abs(a.cut(b).Volume()) < 1e-6
    assert abs(b.cut(a).Volume()) < 1e-6
    assert len(state.active_bodies) == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_small_twist_rounds_to_straight_only_when_decoded_zero(sign):
    f = operation("ExtrudeFeature")
    f.update(
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(1),
        twist_angle=parameter(sign * math.radians(0.1), "TwistAngle"),
    )
    import cadquery as cq

    real = cq.Solid.extrudeLinearWithRotation
    for mode in ("direct", "exact"):
        with patch("cadquery.Solid.extrudeLinearWithRotation", wraps=real) as kernel:
            result, _ = run(f, prefix(), {}, mode)
            assert kernel.called
            assert result.context.bodies[result.active_bodies[0]].isValid()
    with patch(
        "cadquery.Solid.extrudeLinearWithRotation",
        side_effect=AssertionError("zero twist entered rotating kernel"),
    ):
        result, decoded = run(f, prefix(), {}, "quantized")
    assert decoded["twist_angle"]["value"] == 0
    assert result.context.bodies[result.active_bodies[0]].isValid()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "kind", ["fillet", "equal", "two_one", "two_two", "shell_body", "shell_face"]
)
def test_zero_detail_parameters_rejected_before_kernel(mode, kind):
    state = box()
    selections = {}
    bindings = []

    def use(c, path):
        sid = f"selection_{len(selections) + 1:06d}"
        selections[sid] = dict(
            geometry=plain(c.geometry), locator=plain(c.metadata["locator"])
        )
        bindings.append(
            dict(
                json_path="$.features.feature_test." + path,
                execution_candidate=key_dict(c),
            )
        )
        return dict(selection=sid, source=dict(type="Body", body="body_000001"))

    # Quantized .0005 collapses to zero; exact paths exercise literal zero.
    value = 0.0005 if mode == "quantized" else 0
    if kind.startswith("shell"):
        inputs = dict(bodies=[dict(body="body_000001")], faces=[])
        if kind == "shell_face":
            inputs = dict(
                bodies=[], faces=[use(state.bank("FACE")[0], "input_entities.faces[0]")]
            )
        f = dict(
            type="ShellFeature",
            input_entities=inputs,
            inside_thickness=parameter(value, "ShellThickness"),
            outside_thickness=parameter(0, "ShellThickness"),
            shell_type="Sharp",
            is_tangent_chain=False,
        )
        code = "empty_thickness"
    else:
        edge = next(
            e
            for e in state.bank("EDGE")
            if abs(e.geometry["start_point"]["z"] - e.geometry["end_point"]["z"]) > 0.9
        )
        f = dict(
            type="FilletFeature" if kind == "fillet" else "ChamferFeature",
            edge_propagation="TangentChain",
        )
        if kind.startswith("two"):
            support = edge.kernel_entity.ancestors(
                state.context.bodies["body_000001"], "Face"
            ).Faces()[0]
            face = next(
                c for c in state.bank("FACE") if c.kernel_entity.isSame(support)
            )
            f.update(
                chamfer_type="TwoDistancesChamferType",
                input_entities=dict(
                    edge_sides=[
                        dict(
                            edge=use(edge, "input_entities.edge_sides[0].edge"),
                            distance_one_face=use(
                                face, "input_entities.edge_sides[0].distance_one_face"
                            ),
                        )
                    ]
                ),
                distance_one=parameter(
                    value if kind == "two_one" else 0.1, "ChamferDistance"
                ),
                distance_two=parameter(
                    value if kind == "two_two" else 0.1, "ChamferDistance"
                ),
            )
        else:
            f["input_entities"] = dict(edges=[use(edge, "input_entities.edges[0]")])
            if kind == "fillet":
                f["radius"] = parameter(value, "FilletRadius")
            else:
                f.update(
                    chamfer_type="EqualDistanceChamferType",
                    distance=parameter(value, "ChamferDistance"),
                )
        code = "empty_radius" if kind == "fillet" else "empty_distance"
    before = (
        state.active_bodies,
        tuple(state.context.bodies),
        deepcopy(state.features),
    )
    with (
        patch("cadquery.Workplane.fillet", side_effect=AssertionError("kernel called")),
        patch(
            "cadquery.Workplane.chamfer", side_effect=AssertionError("kernel called")
        ),
        patch("cadquery.Workplane.shell", side_effect=AssertionError("kernel called")),
    ):
        with pytest.raises(CRSValidationError) as caught:
            run(f, state, selections, mode, bindings=bindings)
    assert caught.value.code == code
    assert (state.active_bodies, tuple(state.context.bodies), state.features) == before
