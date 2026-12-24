"""Free generation → direct CRS execution → Native from actual committed BReps."""

import json
from pathlib import Path
from pcad_extended.conditioning.history import attach_prefix, committed
import numpy as np
from pcad_extended.representation.grammar import (
    TOKEN_ID,
    pointer_selections,
    VOCABULARY,
)
from pcad_extended.execution.state import State, candidate_snapshot
from pcad_extended.execution.executor import execute
from pcad_extended.candidates.brep_sampling import sample_owner
from pcad_extended.candidates.native import declared_arrays


def write_live_snapshot(state, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    owners = []
    for body, shape in state.context.bodies.items():
        block = "live-" + body
        if not (root / f"{block}.json").exists():
            sample_owner(
                shape, body, state.global_transform, root / block, in_model_frame=True
            )
        owners.append(dict(owner=body, block=block))
    profiles = {
        pid: dict(geometry=p, transform=t)
        for pid, (p, t) in state.context.profiles.items()
    }
    arrays, declared = declared_arrays(profiles, state.context.references)
    np.savez_compressed(root / f"declared-{state.step_index:06d}.npz", **arrays)
    banks, parameters = candidate_snapshot(state)
    snapshot = dict(
        step_index=state.step_index,
        global_transform=state.global_transform,
        owners=owners,
        active_bodies=list(state.active_bodies),
        **declared,
        candidate_banks=banks,
        parameter_candidates=parameters,
    )
    (root / f"state-{state.step_index:06d}.json").write_text(json.dumps(snapshot))
    return snapshot


def rollout(
    model,
    inputs,
    output,
    *,
    global_transform,
    max_actions=734,
    max_tokens=14770,
    max_context=20992,
    export=True,
):
    """No target actions, slots, selections, or future states are accepted."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    state = State(global_transform=global_transform)
    model.eval()
    (output / "normalization.json").write_text(
        json.dumps({"global": global_transform}, indent=2)
    )
    stage = "native"
    history = []
    trace = {}
    try:
        with (output / "events.jsonl").open("x") as events:
            for _ in range(max_actions + 1):
                stage = "native"
                snapshot = write_live_snapshot(state, output / "native")
                if hasattr(model, "entity_prefix"):
                    attach_prefix(snapshot, history)
                else:
                    snapshot["action_history"] = list(history)
                stage = "generation"
                trace = {}
                ids, pointer_values, _ = model.generate(
                    inputs,
                    snapshot,
                    output / "native",
                    max_tokens=max_tokens,
                    max_context=max_context,
                    trace=trace,
                )
                selected = pointer_selections(ids, pointer_values)
                terminal = ids[0] == TOKEN_ID["<em>"]
                events.write(
                    json.dumps(
                        dict(
                            action_index=state.step_index,
                            value_ids=ids,
                            visible_tokens=[VOCABULARY[i] for i in ids],
                            pointer_values=pointer_values,
                        )
                    )
                    + "\n"
                )
                events.flush()
                if not terminal and state.step_index == max_actions:
                    raise ValueError("generation_action_limit")
                stage = "execution"
                state, result = execute(ids, selected, state, terminal=terminal)
                if not terminal:
                    if hasattr(model, "entity_prefix"):
                        outputs = len(state.context.bodies) - len(snapshot["owners"])
                        history.append(committed(ids, pointer_values, outputs))
                    else:
                        history.append(ids[0])
                if terminal:
                    document = dict(
                        schema_version="0.7-draft",
                        features=state.features,
                        sequence=state.sequence,
                        selections=state.context.selections,
                        result_bodies=[{"body": b} for b in result],
                    )
                    (output / "generated-crs.json").write_text(
                        json.dumps(document, indent=2)
                    )
                    if export:
                        stage = "export"
                        from pcad_extended.inference.export import export_bodies

                        export_bodies(state, result, output)
                    return state, result
        raise ValueError("generation_action_limit")
    except Exception as exc:
        failure = dict(
            stage=stage,
            error=repr(exc),
            committed_actions=state.step_index,
            active_bodies=list(state.active_bodies),
            completed=False,
            generated_action=trace,
        )
        if state.active_bodies and export:
            try:
                from pcad_extended.inference.export import export_bodies

                failure["partial_export"] = export_bodies(
                    state, state.active_bodies, output, partial=True
                )
            except Exception as export_error:
                failure["partial_export_error"] = repr(export_error)
        (output / "failure.json").write_text(json.dumps(failure, indent=2))
        raise
