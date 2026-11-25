"""Write sampled owner blocks and the per-step candidate indexes."""

import json
import numpy as np
from cadquery2crs.representation.ir import RefKind
from pcad_extended.candidates.brep_sampling import sample_owner
from pcad_extended.candidates.native import declared_arrays, FrozenState
from pcad_extended.execution.state import plain, key_dict, candidate_snapshot
from pcad_extended.representation.grammar import BANK_KINDS


def dump(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def raw_snapshot(state):
    return dict(
        step_index=state.step_index,
        active_bodies=list(state.active_bodies),
        candidates={
            kind: [
                dict(
                    key=key_dict(c),
                    geometry=plain(c.geometry),
                    metadata=plain(c.metadata),
                )
                for c in state.candidates(RefKind(kind), include_historical=True)
            ]
            for kind in BANK_KINDS
        },
    )


def write_snapshot(state, source, normalization, native, blocks):
    """Sample each actual owner once unless its executed topology changes."""
    raw = raw_snapshot(state)
    owners = []
    sampled = 0
    for body, shape in state.context.bodies.items():
        identity = [
            r
            for kind in ("FACE", "EDGE")
            for r in raw["candidates"][kind]
            if r["key"]["owner"] == body
        ]
        # Historical status changes do not change sampling or local CandidateKeys.
        identity = [
            dict(
                key=r["key"],
                geometry=r["geometry"],
                locator=r["metadata"].get("locator"),
            )
            for r in identity
        ]
        previous = blocks.get(body)
        if previous is None or previous["identity"] != identity:
            block = f"body-{body}-at-{state.step_index:06d}"
            info = sample_owner(shape, body, normalization["global"], native / block)
            info["production"] = "reconstructed_pruned_crs"
            dump(native / f"{block}.json", info)
            blocks[body] = dict(identity=identity, block=block)
            sampled += 1
        owners.append(dict(owner=body, block=blocks[body]["block"]))
    frozen = FrozenState(raw, source, normalization)
    banks, parameters = candidate_snapshot(frozen)
    arrays, declared = declared_arrays(frozen.profile_data, frozen.reference_data)
    np.savez_compressed(native / f"declared-{state.step_index:06d}.npz", **arrays)
    snapshot = dict(
        step_index=state.step_index,
        global_transform=normalization["global"],
        owners=owners,
        active_bodies=list(state.active_bodies),
        candidate_banks=banks,
        parameter_candidates=parameters,
        **declared,
    )
    dump(native / f"state-{state.step_index:06d}.json", snapshot)
    # Exact reconstructed candidates support subsequent compilation/validation.
    dump(native / f"candidates-{state.step_index:06d}.json", raw)
    return sampled, max(map(len, banks.values()))
