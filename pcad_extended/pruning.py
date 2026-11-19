"""Derived dependency closure only; canonical CRS and Native remain immutable."""

from copy import deepcopy
from collections import Counter
from cadquery2crs.crs.reconstruction import _consumed_bodies
from .runtime import HANDLERS


def walk(value):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def remap(value, ids):
    if isinstance(value, dict):
        return {ids.get(k, k): remap(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, ids) for v in value]
    if isinstance(value, str):
        return ids.get(value, value)
    return value


def prune(document, *, require_live_results=True):
    features = document["features"]
    producer = {}
    profiles = {}
    references = {}
    for fid, f in features.items():
        for out in f.get("body_outputs", []):
            producer[out["body"]] = fid
        if f["type"] == "Sketch":
            profiles.update({k: fid for k in f["profiles"]})
            references.update({k: fid for k in f["references"]})
    roots = [r["body"] for r in document["result_bodies"]]
    if not roots or len(roots) != len(set(roots)):
        raise ValueError("pruning:invalid_results")
    needed_bodies = set()
    needed_features = set()
    needed_profiles = set()
    needed_references = set()

    def body(b):
        if b in needed_bodies:
            return
        if b not in producer:
            raise ValueError("pruning:missing_body:" + b)
        needed_bodies.add(b)
        feature(producer[b])

    def profile(pid):
        if pid in needed_profiles:
            return
        needed_profiles.add(pid)
        feature(profiles[pid])

    def reference(rid):
        if rid in needed_references:
            return
        needed_references.add(rid)
        fid = references[rid]
        feature(fid)
        # Follow only the selected reference's explicit dependencies; an unused
        # projected reference must not keep its source branch alive.
        inputs(features[fid]["references"][rid])

    def inputs(value):
        for item in walk(value):
            if isinstance(item, dict):
                if "body" in item:
                    body(item["body"])
                if item.get("type") == "SketchReference":
                    reference(item["reference"])
            elif isinstance(item, str) and item in profiles:
                profile(item)

    def feature(fid):
        if fid in needed_features:
            return
        needed_features.add(fid)
        f = features[fid]
        ignored = {"body_outputs", "bounding_box", "name"}
        if f["type"] == "Sketch":
            ignored.update(("profiles", "references"))
        for out in f.get("body_outputs", []):
            for ref in out.get("predecessors", []):
                body(ref["body"])
        inputs({k: v for k, v in f.items() if k not in ignored})

    for root in roots:
        body(root)
    retained = [e for e in document["sequence"] if e["feature"] in needed_features]
    retained_features = {}
    removed_profiles = []
    removed_references = []
    for e in retained:
        fid = e["feature"]
        f = deepcopy(features[fid])
        if f["type"] == "Sketch":
            removed_profiles.extend(
                p for p in f["profiles"] if p not in needed_profiles
            )
            removed_references.extend(
                r for r in f["references"] if r not in needed_references
            )
            f["profiles"] = {
                p: v for p, v in f["profiles"].items() if p in needed_profiles
            }
            f["references"] = {
                r: v for r, v in f["references"].items() if r in needed_references
            }
        retained_features[fid] = f
    # Never change a retained action to hide sibling outputs. Such an edit can
    # change Split side ordering, Boolean connectivity or input pairing.
    for e in retained:
        f = features[e["feature"]]
        extra = [
            o["body"]
            for o in f.get("body_outputs", [])
            if o["body"] not in needed_bodies
        ]
        if extra:
            raise ValueError("pruning:unsafe_partial_outputs:" + f["type"])
    active = []
    for e in retained:
        f = features[e["feature"]]
        consumed = _consumed_bodies(f, f.get("body_outputs", []))
        active = [b for b in active if b not in consumed] + [
            o["body"] for o in f.get("body_outputs", [])
        ]
    if require_live_results and set(active) != set(roots):
        raise ValueError(
            "pruning:final_live_body_mismatch:"
            + ",".join(sorted(set(active) ^ set(roots)))
        )
    ids = {}
    counts = Counter()
    body_count = profile_count = ref_count = 0
    for e in retained:
        fid = e["feature"]
        f = retained_features[fid]
        prefix = HANDLERS[f["type"]].id_prefix
        counts[prefix] += 1
        ids[fid] = f"{prefix}_{counts[prefix]:06d}"
        if f["type"] == "Sketch":
            for pid in f["profiles"]:
                profile_count += 1
                ids[pid] = f"profile_{profile_count:06d}"
            for rid in f["references"]:
                ref_count += 1
                ids[rid] = f"reference_{ref_count:06d}"
        for o in f.get("body_outputs", []):
            body_count += 1
            ids[o["body"]] = f"body_{body_count:06d}"
    used_selections = list(
        dict.fromkeys(
            v["selection"]
            for e in retained
            for v in walk(retained_features[e["feature"]])
            if isinstance(v, dict) and "selection" in v
        )
    )
    derived = {
        "schema_version": document["schema_version"],
        "features": {
            ids[e["feature"]]: remap(retained_features[e["feature"]], ids)
            for e in retained
        },
        "sequence": [
            dict(index=i, type=e["type"], feature=ids[e["feature"]])
            for i, e in enumerate(retained)
        ],
        "selections": {
            k: remap(document["selections"][k], ids) for k in used_selections
        },
        "result_bodies": [dict(body=ids[b]) for b in roots],
    }
    # CRS requires selection IDs in validator-defined first-use order. Removing
    # a branch can leave gaps even when all Body/Profile IDs were rekeyed.
    from cadquery2crs.crs.contexts import ValidationContext
    from cadquery2crs.crs.validation import _commit_validation_outputs

    context = ValidationContext(selections=derived["selections"])
    for entry in derived["sequence"]:
        fid = entry["feature"]
        f = derived["features"][fid]
        path = "$.features." + fid
        effects = HANDLERS[f["type"]].validate(f, path, context)
        if effects.exposed_profiles:
            context.sketches[fid] = set(effects.exposed_profiles)
            context.profiles.update(
                {p: (fid, f["profiles"][p]) for p in effects.exposed_profiles}
            )
        if "body_outputs" in f:
            _commit_validation_outputs(f["body_outputs"], fid, path, context)
        context.seen_features.add(fid)
    selection_ids = {
        old: f"selection_{i:06d}"
        for i, old in enumerate(dict.fromkeys(context.selection_use_order), 1)
    }
    derived = remap(derived, selection_ids)
    ids.update(selection_ids)
    metadata = dict(
        source_actions=len(document["sequence"]),
        retained_actions=len(retained),
        removed_actions=len(document["sequence"]) - len(retained),
        source_steps=[document["sequence"].index(e) for e in retained],
        id_map=ids,
        removed_profiles=removed_profiles,
        removed_references=removed_references,
        source_result_bodies=roots,
        derived_result_bodies=[ids[b] for b in roots],
        final_live_bodies=[ids[b] for b in active],
    )
    return derived, metadata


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
