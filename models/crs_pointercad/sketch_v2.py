"""Opt-in L4 compiler over authoritative B+ emission descriptors (no OCC).

Local endpoint: <lv> x <lv> y defines the next loop-local vertex;
<iv> reuses the previous boundary at a start, or V0 at an end (closure).
Indices are deterministic loop state, not another scalar regression target.
Raw SI values remain in atoms/sidecars; the collator owns numeric slots.
"""

from copy import deepcopy
import re
import math

VERSION = "sketch-v2.1"


def same_loop_endpoint(a, b):
    """Only adjacent/closure references, never global coordinate deduplication.

    8 double-precision ULPs at the local point magnitude cover independently
    evaluated coordinates. Floor 1e-18 m handles arithmetic near zero; unlike
    executor 1e-6 m this does not join geometrically distinct small features.
    Original coordinates remain verbatim in vertex_topology.value_si.
    """
    magnitude = max(*(abs(v) for v in a), *(abs(v) for v in b))
    tolerance = max(1e-18, 8 * math.ulp(magnitude))
    return max(abs(x - y) for x, y in zip(a, b)) <= tolerance


class PositionMap:
    """Half-open boundary map plus surviving/aliased atom positions."""

    def __init__(self, size, deleted, aliases=None):
        self.deleted = set(deleted)
        self.aliases = aliases or {}
        self.boundaries = [0]
        for i in range(size):
            self.boundaries.append(self.boundaries[-1] + (i not in self.deleted))

    def atom(self, p):
        return self.boundaries[self.aliases.get(p, p)]

    def remap(self, value, key=""):
        if value is None:
            return None
        if isinstance(value, dict):
            if key == "span" or {"start", "end", "action_index"} <= value.keys():
                return {
                    k: self.boundaries[v] if k in ("start", "end") else self.remap(v, k)
                    for k, v in value.items()
                }
            return {k: self.remap(v, k) for k, v in value.items()}
        if isinstance(value, list):
            if key.endswith("_positions"):
                return [self.atom(p) for p in value if p not in self.deleted]
            if key == "components" and value and isinstance(value[0], list):
                return [
                    [name, self.atom(p)] for name, p in value if p not in self.deleted
                ]
            return [self.remap(v) for v in value]
        if type(value) is int and key in ("start", "end"):
            return self.boundaries[value]
        if type(value) is int and (
            key in ("position", "atom_index") or key.endswith("_position")
        ):
            return self.atom(value)
        return value


def _clamped(descriptors, tokens):
    vals = {
        d["component"]: float(tokens[d["position"]])
        for d in descriptors
        if d["category"] == "numeric"
    }
    degree = int(vals.get("degree", -1))
    knots = [v for k, v in vals.items() if k and k.startswith("knots[")]
    cps = {k.split("]")[0] for k in vals if k and k.startswith("control_points[")}
    periodic = [
        tokens[d["position"]]
        for d in descriptors
        if d["json_path"].endswith(".is_periodic")
    ]
    return (
        degree >= 1
        and periodic[-1:] == ["false"]
        and len(cps) > degree
        and len(knots) == len(cps) + degree + 1
        and knots[0] < knots[-1]
        and knots[: degree + 1] == [knots[0]] * (degree + 1)
        and knots[-degree - 1 :] == [knots[-1]] * (degree + 1)
    )


def compile_sketch_v2(record):
    """Return a new supervision; never mutate its source or candidate banks."""
    from .native_v05 import validate_v06_targets, canonical_digest
    from .numeric_v2 import numeric_role

    if record.get("sketch_version"):
        raise ValueError("compile v2 from original B+ supervision only")
    validate_v06_targets(record)
    r = deepcopy(record)
    command = r["command"]
    tokens, descriptors = command["tokens"], command["emission_descriptors"]
    registries, replacements, deleted, topology, fallbacks = {}, {}, set(), [], []
    aliases = {}
    record_spans = {t["record_id"]: t["span"] for t in r["record_targets"]}
    for layout in command["record_layouts"]:
        path, kind = layout["json_path"], layout["record_type"]
        if ".profile_curves[" not in path:
            continue
        span = record_spans[layout["record_id"]]
        ds = descriptors[span["start"] : span["end"]]
        if not ds or ds[0].get("coordinate_context") != "SKETCH_LOCAL_2D":
            continue
        fields = {d["component"]: d for d in ds if d["category"] == "numeric"}
        endpoints = []
        if kind in ("Line3D", "Arc3D"):
            endpoints = ["start_point", "end_point"]
        elif kind in ("Polyline3D", "NurbsCurve3D"):
            prefix = "points" if kind == "Polyline3D" else "control_points"
            indices = sorted(
                {
                    int(m.group(1))
                    for f in fields
                    if f
                    for m in [re.match(prefix + r"\[(\d+)\]\.x$", f)]
                    if m
                }
            )
            if kind == "NurbsCurve3D" and not _clamped(ds, tokens):
                fallbacks.append(
                    {
                        "path": path,
                        "kind": kind,
                        "reason": "periodic_or_unconfirmed_clamping",
                    }
                )
            elif indices:
                endpoints = [f"{prefix}[{indices[0]}]", f"{prefix}[{indices[-1]}]"]
        elif kind == "EllipticalArc3D":
            fallbacks.append(
                {
                    "path": path,
                    "kind": kind,
                    "reason": "analytic_endpoints_retained_no_topology_alias",
                }
            )
        loop = path.split(".profile_curves[")[0]
        registry = registries.setdefault(
            (layout["action_index"], loop), {"vertices": [], "previous": None}
        )
        if not endpoints:
            registry["previous"] = None
        for endpoint_index, field in enumerate(endpoints):
            x, y = fields.get(field + ".x"), fields.get(field + ".y")
            if x is None or y is None:
                raise ValueError(f"missing endpoint components: {path}.{field}")
            p = x["marker_position"]
            if (x["position"], y["marker_position"], y["position"]) != (
                p + 1,
                p + 2,
                p + 3,
            ):
                raise ValueError(
                    "local point does not have the retained <lv>x<lv>y layout"
                )
            value = (float(tokens[p + 1]), float(tokens[p + 3]))
            reference = (
                registry["previous"]
                if endpoint_index == 0
                else (0 if registry["vertices"] else None)
            )
            new = reference is None or not same_loop_endpoint(
                registry["vertices"][reference], value
            )
            if new:
                index = len(registry["vertices"])
                registry["vertices"].append(value)
            else:
                index = reference
            registry["previous"] = index
            topology.append(
                {
                    "loop": loop,
                    "path": path + "." + field,
                    "position": p,
                    "vertex": index,
                    "definition": new,
                    "value_si": list(value),
                }
            )
            if not new:
                replacements[p] = "<iv>"
                deleted.update((p + 1, p + 2, p + 3))
                aliases.update({p + offset: p for offset in (1, 2, 3)})
    mapping = PositionMap(len(tokens), deleted, aliases)
    for p, atom in replacements.items():
        tokens[p] = atom
    for t in r["grammar_targets"]:
        if t["position"] in replacements:
            t["label"] = replacements[t["position"]]
            t["label_index"] = r["grammar_vocabulary"].index(t["label"])
    channels = (
        "grammar_targets",
        "geometry_scalar_targets",
        "parameter_targets",
        "text_targets",
        "pointer_targets",
        "record_targets",
        "derived_targets",
        "deterministic_targets",
        "declaration_targets",
    )
    for channel in channels:
        r[channel] = mapping.remap(
            [t for t in r[channel] if t["position"] not in deleted]
        )
    command["tokens"] = [t for i, t in enumerate(tokens) if i not in deleted]
    command["sources"] = [
        s for i, s in enumerate(command["sources"]) if i not in deleted
    ]
    command["emission_descriptors"] = [
        d for d in descriptors if d["position"] not in deleted
    ]
    for key in tuple(command):
        if key not in ("tokens", "sources", "operations"):
            command[key] = mapping.remap(command[key], key)
    r["sketch_version"] = VERSION
    r["position_map"] = {
        "boundaries": mapping.boundaries,
        "deleted_atoms": sorted(deleted),
        "atom_aliases": {str(k): mapping.atom(k) for k in aliases},
    }
    r["vertex_topology"] = mapping.remap(topology)
    r["sketch_fallbacks"] = fallbacks
    r["legacy_pointer_targets"] = deepcopy(record["pointer_targets"])
    r["numeric_sidecar"] = [
        dict(
            position=d["position"],
            value=float(command["tokens"][d["position"]]),
            numeric_role=numeric_role(
                d["numeric_kind"], d["json_path"], d.get("component")
            ),
            numeric_type=d["numeric_kind"],
            action_index=d["action_index"],
            record_id=d.get("record_id"),
            component=d.get("component"),
            field=d["field"],
            json_path=d["json_path"],
        )
        for d in command["emission_descriptors"]
        if d["category"] == "numeric"
    ]
    r["legacy_digests"] = {
        k: r[k]
        for k in ("command_sha256", "emission_sha256", "bindings_sha256")
        if k in r
    }
    r["command_sha256"] = canonical_digest(command["tokens"])
    r["emission_sha256"] = canonical_digest(command["emission_descriptors"])
    r["bindings_sha256"] = canonical_digest(r["pointer_targets"])
    validate_v06_targets(r)
    assert r["candidate_banks"] == record["candidate_banks"]
    return r


def compile_overlay_v2(overlay):
    result = deepcopy(overlay)
    result["supervision"] = compile_sketch_v2(overlay["supervision"])
    m = result["supervision"]["position_map"]["boundaries"]
    for association in result.get("pointer_associations", ()):
        association["position"] = m[association["position"]]
    result["sketch_version"] = VERSION
    return result
