"""Sample source-prefix geometry and bind CRS selections to current candidates."""

import json
import time
from collections import defaultdict
import numpy as np
from cadquery2crs.crs.geometry.selection import (
    resolve_selection_use,
    resolve_workplane_face_use,
    resolve_edge_batch_assignment,
)
from cadquery2crs.crs.reconstruction import reconstruct_v07_document
from cadquery2crs.representation.ir import RefKind
from .native import sample_owner, declared_arrays, FrozenState
from .normalization import global_transform
from .runtime import State, plain, key_dict, candidate_snapshot
from .grammar import BANK_KINDS


def dump(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def selection_uses(value, path):
    if isinstance(value, dict):
        if "selection" in value and "source" in value:
            yield path, value
        else:
            for k, v in value.items():
                yield from selection_uses(v, path + "." + k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from selection_uses(v, f"{path}[{i}]")


def execution_bindings(feature, fid, state):
    """Resolve current use sites against the reconstructed prefix, never old IDs."""
    uses = list(selection_uses(feature, "$.features." + fid))
    rows = []
    grouped = defaultdict(list)
    for path, use in uses:
        if use["source"]["type"] != "Body":
            continue
        owner = use["source"]["body"]
        geometry = state.context.selections[use["selection"]]["geometry"]
        kind = (
            RefKind.FACE
            if geometry["type"].endswith("Surface") or path.endswith(".reference_plane")
            else RefKind.EDGE
        )
        grouped[(owner, kind)].append((path, use))
    for (owner, kind), entries in grouped.items():
        candidates = state.candidates(kind, body=owner, include_historical=True)
        if kind == RefKind.EDGE and feature["type"] in (
            "FilletFeature",
            "ChamferFeature",
        ):
            entities = resolve_edge_batch_assignment(
                [use for _, use in entries], state.context, state.context.bodies[owner]
            )
        else:
            entities = [
                resolve_workplane_face_use(use, state.context)
                if path.endswith(".reference_plane")
                else resolve_selection_use(
                    use,
                    state.context,
                    expected="face" if kind == RefKind.FACE else "edge",
                    shell_marker=feature["type"] == "ShellFeature",
                )
                for path, use in entries
            ]
        for (path, use), entity in zip(entries, entities):
            matches = [
                c
                for c in candidates
                if c.kernel_entity is entity or c.kernel_entity.isSame(entity)
            ]
            if len(matches) != 1:
                raise ValueError("binding:nonunique_execution_candidate:" + path)
            rows.append(
                dict(
                    json_path=path,
                    selection=use["selection"],
                    execution_candidate=key_dict(matches[0]),
                )
            )
    return rows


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


def replay_source_prefixes(document, source, destination):
    """Run original CRS and capture Native and selection bindings as it executes."""
    normalization = {"global": global_transform(source)}
    dump(destination / "normalization.json", normalization)
    native = destination / "native"
    native.mkdir()
    blocks = {}
    bindings = []
    binding_errors = []
    sampled = 0
    max_bank = 0
    native_started = time.monotonic()

    def capture(step, _entry, context, active, graph):
        nonlocal sampled, max_bank
        state = State(
            context=context,
            active_bodies=active,
            body_graph=graph,
            sequence=tuple(source["sequence"][:step]),
        )
        count, size = write_snapshot(state, source, normalization, native, blocks)
        sampled += count
        max_bank = max(max_bank, size)
        if step < len(source["sequence"]):
            fid = source["sequence"][step]["feature"]
            try:
                bindings.extend(execution_bindings(source["features"][fid], fid, state))
            except OSError:
                raise
            except Exception as exc:
                binding_errors.append(
                    dict(step=step, reason=f"{type(exc).__name__}:{exc}")
                )

    result = reconstruct_v07_document(document, validate=False, _on_step=capture)
    if not result.success:
        dump(
            destination / "reconstruction.json",
            dict(
                success=False,
                failure_kind=result.failure_kind,
                feature=result.feature_id,
                error=result.error,
                checkpoints=result.checkpoints,
            ),
        )
        raise ValueError(
            f"reconstruction:{result.failure_kind}:{result.feature_id}:{result.error}"
        )
    roots = [r["body"] for r in source["result_bodies"]]
    if any(b not in result.bodies for b in roots):
        raise ValueError("reconstruction:missing_result_root")
    dump(
        destination / "reconstruction.json",
        dict(
            success=True,
            result_bodies=roots,
            checkpoints=result.checkpoints,
            owner_mapping="CRS executor output declarations",
            final_geometry="declared result roots",
            native_blocks=sampled,
        ),
    )
    return (
        bindings,
        binding_errors,
        dict(
            native_seconds=time.monotonic() - native_started,
            native_blocks=sampled,
            max_candidate_bank=max_bank,
        ),
    )
