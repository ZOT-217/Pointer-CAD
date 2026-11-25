"""Analytic solid-operation checks with current-state pointers, in three paths."""

import math

import pytest
from test_pcad_foundation_layers import MODES, extent, operation, prefix, run, sketch
from pcad_extended.execution.executor import commit
from pcad_extended.execution.state import key_dict, plain
from pcad_extended.execution.lowering import parameter


def box(state=None, origin=(0, 0, 0)):
    if state is None:
        state = prefix()
        profile = "profile_000001"
    else:
        f, selections = sketch(origin)
        profile = "profile_000002"
        f["profiles"][profile] = f["profiles"].pop("profile_000001")
        state = commit(f, selections, state)
    f = operation("ExtrudeFeature")
    f.update(
        profiles=[profile],
        start_extent=dict(type="ProfilePlaneStartDefinition"),
        extent_type="OneSideFeatureExtentType",
        extent_one=extent(1),
    )
    return commit(f, {}, state)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "kind,volume", [("Union", 1.5), ("Cut", 0.5), ("Intersect", 0.5)]
)
@pytest.mark.parametrize("cleanup", ["UnifySameDomain", "PreserveGeneratedTopology"])
def test_boolean_overlap(mode, kind, volume, cleanup):
    state = box(box(), (0.5, 0, 0))
    f = dict(
        type="BooleanFeature",
        operation=kind + "BooleanOperation",
        target_bodies=[dict(body="body_000001")],
        tool_bodies=[dict(body="body_000002")],
        keep_tools=False,
        cleanup=cleanup,
    )
    result, _ = run(f, state, {}, mode)
    assert len(result.active_bodies) == 1
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid()
    assert len(shape.Solids()) == 1
    assert shape.Volume() / 1e9 == pytest.approx(volume, abs=1e-9)
    expected_x = {"Union": 0.75, "Cut": 0.25, "Intersect": 0.75}[kind]
    assert shape.Center().x / 1000 == pytest.approx(expected_x, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["fillet", "equal", "two"])
@pytest.mark.parametrize("count", [1, 2])
def test_vertical_edge_details(mode, kind, count):
    state = box()
    selections = {}
    bindings = []

    def use(candidate, path):
        sid = f"selection_{len(selections) + 1:06d}"
        selections[sid] = dict(
            geometry=plain(candidate.geometry),
            locator=plain(candidate.metadata["locator"]),
        )
        bindings.append(
            dict(
                json_path="$.features.feature_test." + path,
                execution_candidate=key_dict(candidate),
            )
        )
        return dict(selection=sid, source=dict(type="Body", body="body_000001"))

    edges = [
        e
        for e in state.bank("EDGE")
        if e.geometry["type"] == "Line3D"
        and abs(e.geometry["start_point"]["z"] - e.geometry["end_point"]["z"]) > 0.9
    ][:count]
    assert len(edges) == count
    f = dict(
        type="FilletFeature" if kind == "fillet" else "ChamferFeature",
        edge_propagation="TangentChain",
    )
    if kind == "two":
        pairs = []
        for i, e in enumerate(edges):
            support = e.kernel_entity.ancestors(
                state.context.bodies["body_000001"], "Face"
            ).Faces()[0]
            face = next(
                c for c in state.bank("FACE") if c.kernel_entity.isSame(support)
            )
            pairs.append(
                dict(
                    edge=use(e, f"input_entities.edge_sides[{i}].edge"),
                    distance_one_face=use(
                        face, f"input_entities.edge_sides[{i}].distance_one_face"
                    ),
                )
            )
        f.update(
            chamfer_type="TwoDistancesChamferType",
            input_entities=dict(edge_sides=pairs),
            distance_one=parameter(0.1, "ChamferDistance"),
            distance_two=parameter(0.2, "ChamferDistance"),
        )
    else:
        f["input_entities"] = dict(
            edges=[use(e, f"input_entities.edges[{i}]") for i, e in enumerate(edges)]
        )
        if kind == "fillet":
            f["radius"] = parameter(0.1, "FilletRadius")
        else:
            f.update(
                chamfer_type="EqualDistanceChamferType",
                distance=parameter(0.1, "ChamferDistance"),
            )
    result, decoded = run(f, state, selections, mode, bindings=bindings)
    assert len(result.active_bodies) == 1
    shape = result.context.bodies[result.active_bodies[0]]
    assert shape.isValid()
    assert len(shape.Solids()) == 1
    if kind == "fillet":
        r = decoded["radius"]["value"]
        removed = count * (1 - math.pi / 4) * r * r
    elif kind == "equal":
        d = decoded["distance"]["value"]
        removed = count * d * d / 2
    else:
        removed = (
            count
            * decoded["distance_one"]["value"]
            * decoded["distance_two"]["value"]
            / 2
        )
    assert shape.Volume() / 1e9 == pytest.approx(1 - removed, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("cleanup", ["UnifySameDomain", "PreserveGeneratedTopology"])
def test_boolean_disconnected_union(mode, cleanup):
    state = box(box(), (2, 0, 0))
    f = dict(
        type="BooleanFeature",
        operation="UnionBooleanOperation",
        target_bodies=[dict(body="body_000001")],
        tool_bodies=[dict(body="body_000002")],
        keep_tools=False,
        cleanup=cleanup,
    )
    result, _ = run(f, state, {}, mode)
    assert len(result.active_bodies) == 2
    shapes = [result.context.bodies[b] for b in result.active_bodies]
    assert all(s.isValid() and len(s.Solids()) == 1 for s in shapes)
    assert sum(s.Volume() for s in shapes) / 1e9 == pytest.approx(2, abs=1e-9)
    assert sorted(s.Center().x / 1000 for s in shapes) == pytest.approx(
        [0.5, 2.5], abs=1e-9
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["Cut", "Intersect"])
def test_boolean_empty_result_rejected_without_state_change(mode, kind):
    state = box(box(), (0, 0, 0) if kind == "Cut" else (2, 0, 0))
    f = dict(
        type="BooleanFeature",
        operation=kind + "BooleanOperation",
        target_bodies=[dict(body="body_000001")],
        tool_bodies=[dict(body="body_000002")],
        keep_tools=False,
        cleanup="UnifySameDomain",
    )
    before = (state.active_bodies, tuple(state.context.bodies), len(state.sequence))
    with pytest.raises(ValueError, match="empty_body_result"):
        run(f, state, {}, mode)
    assert (
        state.active_bodies,
        tuple(state.context.bodies),
        len(state.sequence),
    ) == before
