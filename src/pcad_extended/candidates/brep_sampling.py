"""Adapt the shared OCC sampler to PCAD owner blocks for build and rollout."""

import json
from types import SimpleNamespace

import numpy as np
from cadquery2crs.adapters.pointercad.stage2_brep import prepare_native_snapshot
from cadquery2crs.representation.ir import RefKind

from pcad_extended.candidates.native import ARRAY_NAMES
from pcad_extended.execution.state import State, key_dict


def sample_owner(shape, body, global_transform, destination, *, in_model_frame=False):
    """Sample one previously unavailable owner and express it in the global frame."""
    state = State()
    state.context.bodies[body] = shape
    state.active_bodies = (body,)
    state.body_graph[body] = ("terminal", ())
    state.__post_init__()
    state._bodies = state.context.bodies
    state.to_brep = lambda: SimpleNamespace(shape=shape)
    prepared = prepare_native_snapshot(state)
    norm = prepared["normalization"]
    old_center = np.array(norm.movement)
    old_scale = 1 / norm.scale
    # Live shapes already have model coordinates. OCC still parameterizes every
    # line by arc length, so its unit D1 needs the original training scale.
    new_center = np.zeros(3) if in_model_frame else np.array(global_transform["center"])
    new_scale = 1.0 if in_model_frame else global_transform["scale"]
    line_d1_scale = global_transform["scale"] / 1000
    ratio = new_scale / old_scale
    arrays = {}
    for name in ARRAY_NAMES:
        a = prepared[name].copy()
        a[..., :3] = a[..., :3] * ratio + (old_center - new_center) * new_scale
        if name == "face_features":
            a[..., 6] /= ratio**2
        else:
            keys = prepared[
                "edge_keys" if name == "edge_features" else "loose_edge_keys"
            ]
            for i, k in enumerate(keys):
                c = next(
                    c
                    for c in state.candidates(RefKind.EDGE, include_historical=True)
                    if key_dict(c) == k
                )
                a[i, :, 9:12] *= (
                    line_d1_scale if c.geometry["type"] == "Line3D" else ratio
                )
        arrays[name] = a
    metadata = {
        "owner": body,
        "keys": [
            list(prepared[k]) for k in ("face_keys", "edge_keys", "loose_edge_keys")
        ],
        "face_adjacency": list(prepared["face_adjacency"]),
        "production": "sample_missing_terminal_owner_from_certified_step",
    }
    np.savez_compressed(destination.with_suffix(".npz"), **arrays)
    destination.with_suffix(".json").write_text(json.dumps(metadata))
    return metadata
