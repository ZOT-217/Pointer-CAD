"""Check which incident face receives each distance, independently of volume."""

import itertools

import numpy as np
import pytest

from test_pcad_detail_layers import box
from test_pcad_foundation_layers import MODES, run
from pcad_extended.execution.state import key_dict, plain
from pcad_extended.execution.lowering import parameter


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge_axis", range(3))
@pytest.mark.parametrize("corner", list(itertools.product((0, 1), repeat=2)))
@pytest.mark.parametrize("support_index", (0, 1))
def test_two_distance_chamfer_face_assignment(mode, edge_axis, corner, support_index):
    state = box()
    transverse = [axis for axis in range(3) if axis != edge_axis]
    center = np.zeros(3)
    center[edge_axis] = 0.5
    center[transverse] = corner
    edge = next(
        e
        for e in state.bank("EDGE")
        if np.allclose(
            np.array(e.kernel_entity.Center().toTuple()) / 1000,
            center,
            atol=1e-10,
            rtol=0,
        )
    )
    face_axis = transverse[support_index]
    face_coordinate = corner[support_index]
    face = next(
        f
        for f in state.bank("FACE")
        if abs(f.kernel_entity.Center().toTuple()[face_axis] / 1000 - face_coordinate)
        < 1e-10
    )
    selections, bindings = {}, []

    def use(candidate, field):
        sid = f"selection_{len(selections) + 1:06d}"
        selections[sid] = dict(
            geometry=plain(candidate.geometry),
            locator=plain(candidate.metadata["locator"]),
        )
        bindings.append(
            dict(
                json_path="$.features.feature_test.input_entities.edge_sides[0]."
                + field,
                execution_candidate=key_dict(candidate),
            )
        )
        return dict(selection=sid, source=dict(type="Body", body="body_000001"))

    feature = dict(
        type="ChamferFeature",
        chamfer_type="TwoDistancesChamferType",
        edge_propagation="TangentChain",
        input_entities=dict(
            edge_sides=[
                dict(
                    edge=use(edge, "edge"),
                    distance_one_face=use(face, "distance_one_face"),
                )
            ]
        ),
        distance_one=parameter(0.1, "ChamferDistance"),
        distance_two=parameter(0.2, "ChamferDistance"),
    )
    result, decoded = run(feature, state, selections, mode, bindings=bindings)
    assert len(result.active_bodies) == 1
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid()
    vertices = np.array([v.toTuple() for v in shape.Vertices()]) / 1000
    d1 = decoded["distance_one"]["value"]
    d2 = decoded["distance_two"]["value"]
    # Moving within the selected face changes the OTHER transverse coordinate.
    # Its setback must be d1, while the other incident face receives d2.
    for endpoint in (0, 1):
        for support, distance, wrong_distance in (
            (support_index, d1, d2),
            (1 - support_index, d2, d1),
        ):
            p = center.copy()
            p[edge_axis] = endpoint
            changing = 1 - support
            axis = transverse[changing]
            sign = 1 if corner[changing] == 0 else -1
            p[axis] += sign * distance
            assert np.min(np.linalg.norm(vertices - p, axis=1)) < 1e-8
            p[axis] += sign * (wrong_distance - distance)
            assert np.min(np.linalg.norm(vertices - p, axis=1)) > 0.05
