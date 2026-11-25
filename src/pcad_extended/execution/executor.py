"""Execute a PCAD action with the shared CRS kernel and commit on success."""

from copy import deepcopy
from cadquery2crs.crs.contexts import ReconstructionContext, ValidationContext
from cadquery2crs.crs.features import REGISTRY as HANDLERS
from cadquery2crs.crs.execution import body_is_valid, execute_feature
from cadquery2crs.crs.geometry.frame import active_bbox
from pcad_extended.execution.datum_frame import validate_feature
from pcad_extended.execution.lowering import Lowerer
from pcad_extended.execution.state import State
from pcad_extended.representation.grammar import parse, tokens_from_ids


def commit(feature, selections, state):
    """Execute once and commit only an actual successful kernel result."""
    handler = HANDLERS[feature["type"]]
    ordinal = 1 + sum(f["type"] == feature["type"] for f in state.features.values())
    fid = f"{handler.id_prefix}_{ordinal:06d}"
    context = ReconstructionContext(
        sketches=dict(state.context.sketches),
        profiles=dict(state.context.profiles),
        bodies=dict(state.context.bodies),
        selections={**state.context.selections, **selections},
        references=dict(state.context.references),
    )
    effects = execute_feature(feature, context)
    recorded = {"name": f"{handler.display_name} {ordinal}", **deepcopy(feature)}
    graph = dict(state.body_graph)
    active = state.active_bodies
    if feature["type"] == "Sketch":
        if effects.sketch is None:
            raise ValueError("missing_sketch")
        context.sketches[fid] = effects.sketch
        context.references.update(effects.sketch.get("references", {}))
        context.profiles.update(
            {
                k: (p, effects.sketch["transform"])
                for k, p in effects.sketch["profiles"].items()
            }
        )
    else:
        if not effects.produced_shapes:
            raise ValueError("empty_body_result")
        outputs = []
        next_body = len(context.bodies) + 1
        for i, (shape, predecessors) in enumerate(
            zip(effects.produced_shapes, effects.predecessors)
        ):
            valid, reason = body_is_valid(shape)
            if not valid:
                raise ValueError("invalid_brep:" + str(reason))
            body = f"body_{next_body + i:06d}"
            context.bodies[body] = shape
            graph[body] = (fid, predecessors)
            outputs.append(
                dict(body=body, predecessors=[{"body": p} for p in predecessors])
            )
        recorded.update(
            body_outputs=outputs,
            bounding_box=active_bbox(tuple(o["body"] for o in outputs), context.bodies),
        )
        active = tuple(b for b in active if b not in effects.consumed_bodies) + tuple(
            o["body"] for o in outputs
        )
    vc = ValidationContext(
        seen_features=set(state.features),
        bodies={b: row[0] for b, row in graph.items()},
        selections=context.selections,
        references=dict(state.context.references),
    )
    for old_id, old in state.features.items():
        if old["type"] == "Sketch":
            vc.sketches[old_id] = set(old["profiles"])
            vc.profiles.update({p: (old_id, g) for p, g in old["profiles"].items()})
    handler.validate_structure(recorded, "$.action")
    validate_feature(handler, recorded, "$.action", vc, state.global_transform)
    return State(
        context,
        active,
        graph,
        {**state.features, fid: recorded},
        (
            *state.sequence,
            dict(index=state.step_index, type=feature["type"], feature=fid),
        ),
        state.global_transform,
    )


def execute(ids, selected, state, terminal=False):
    tree, events = parse(
        tokens_from_ids(ids), selected, terminal=terminal, bind=state.bind
    )
    if terminal:
        if not state.active_bodies:
            raise ValueError("empty_final_live_bodies")
        return state, list(state.active_bodies)
    lower = Lowerer(state)
    feature = lower.action(tree)
    return commit(feature, lower.selections, state), feature
