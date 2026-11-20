"""Remap historical Native/selection evidence for already-produced overlays.

Current production consumes upstream pruned CRS directly. This module does not
prune construction histories; the authoritative pruning lives in Pipeline.
"""

from copy import deepcopy
from cadquery2crs.crs.pruning import remap
from cadquery2crs.crs.reconstruction import _consumed_bodies


def remap_bindings(bindings, metadata):
    ids = metadata["id_map"]
    out = {"pointer_targets": [], "selections": []}
    for group in out:
        for row in bindings.get(group, []):
            row = deepcopy(row)
            source = row["source"] if group == "pointer_targets" else row
            path = source.get("json_path", "")
            parts = path.split(".")
            if len(parts) < 3 or parts[2] not in ids:
                continue
            if (
                "references" in parts
                and parts[parts.index("references") + 1] not in ids
            ):
                continue
            source["json_path"] = ".".join(ids.get(part, part) for part in parts)
            key = (
                "target_candidate"
                if group == "pointer_targets"
                else "execution_candidate"
            )
            if row.get(key):
                row[key] = remap(row[key], ids)
            out[group].append(row)
    return out


def prefix_native(raw, document, metadata, step):
    """Filter source snapshots to the derived committed prefix, then rekey."""
    ids = metadata["id_map"]
    body_ids = set()
    profile_ids = set()
    reference_ids = set()
    active = []
    reverse = {v: k for k, v in ids.items()}
    for e in document["sequence"][:step]:
        f = document["features"][e["feature"]]
        outputs = [o["body"] for o in f.get("body_outputs", [])]
        body_ids.update(outputs)
        profile_ids.update(f.get("profiles", {}) if f["type"] == "Sketch" else ())
        reference_ids.update(f.get("references", {}))
        consumed = _consumed_bodies(f, f.get("body_outputs", []))
        active = [b for b in active if b not in consumed] + outputs
    allowed = {
        "BODY": body_ids,
        "FACE": body_ids,
        "EDGE": body_ids,
        "PROFILE": profile_ids,
        "SKETCH_REFERENCE": reference_ids,
    }
    data = {"step_index": step, "active_bodies": active, "candidates": {}}
    for kind, owners in allowed.items():
        original = {reverse[b] for b in owners}
        data["candidates"][kind] = [
            remap(r, ids)
            for r in raw["candidates"].get(kind, [])
            if r["key"]["owner"] in original
        ]
    return data, body_ids
