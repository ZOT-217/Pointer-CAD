"""Resolve source CRS selections on the exact replayed prefix."""

from collections import defaultdict
from cadquery2crs.crs.geometry.selection import (
    resolve_selection_use,
    resolve_workplane_face_use,
    resolve_edge_batch_assignment,
)
from cadquery2crs.representation.ir import RefKind
from pcad_extended.execution.state import key_dict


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
