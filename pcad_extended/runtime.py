"""Direct PCAD tree → CRS action fields → existing CRS kernel executor.

Only committed geometry enters CandidateRegistry. No old text parser/codec.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np
from cadquery2crs.crs.contexts import ReconstructionContext, ValidationContext
from cadquery2crs.crs.features import REGISTRY as HANDLERS
from cadquery2crs.crs.reconstruction import execute_feature, _body_is_valid
from cadquery2crs.crs.geometry.frame import active_bbox
from cadquery2crs.crs.geometry.selection import selection_key
from cadquery2crs.runtime import CandidateRegistry, ProfileState, SketchReferenceState
from cadquery2crs.representation.ir import RefKind
from .datum_frame import identity_transform, validate_feature
from .grammar import (
    OP_NAMES,
    parse,
    tokens_from_ids,
    TOKEN_KIND,
    BANK_KINDS,
)
from .geometry import point, xyz, unit, frame, decode_cs, curve, plane_geometry, CS_AXES


def plain(value):
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def key_dict(candidate):
    k = candidate.key
    return dict(kind=k.kind.value, owner=k.owner, local_index=k.local_index)


def parameter(value, role):
    return dict(type="ModelParameter", value=float(value), role=role)


@dataclass
class State:
    context: ReconstructionContext = field(default_factory=ReconstructionContext)
    active_bodies: tuple = ()
    body_graph: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    sequence: tuple = ()
    global_transform: dict = field(default_factory=identity_transform)

    def __post_init__(self):
        self.registry = CandidateRegistry(self, self.context.bodies)

    @property
    def step_index(self):
        return len(self.sequence)

    @property
    def historical_bodies(self):
        return tuple(k for k in self.context.bodies if k not in self.active_bodies)

    @property
    def profiles(self):
        return {k: ProfileState(k, p, t) for k, (p, t) in self.context.profiles.items()}

    @property
    def sketch_references(self):
        return {
            k: SketchReferenceState(k, None, r)
            for k, r in self.context.references.items()
        }

    def candidates(self, kind, **kwargs):
        return self.registry.candidates(kind, **kwargs)

    def bank(self, slot, field=()):
        if slot not in BANK_KINDS:
            raise ValueError("unknown_pointer_type:" + slot)
        candidates = list(self.candidates(RefKind(slot), include_historical=True))
        return tuple(candidates)

    def bind(self, slot, key, field=()):
        matches = [c for c in self.bank(slot, field) if key_dict(c) == key]
        if len(matches) != 1:
            raise ValueError(
                "pointer_absent_from_committed_bank:" + slot + ":" + str(key)
            )
        return matches[0]


def candidate_snapshot(state):
    """Exactly five typed banks from the committed CAD prefix."""
    banks = {slot: [key_dict(c) for c in state.bank(slot)] for slot in BANK_KINDS}
    return banks, []


class Lowerer:
    def __init__(self, state):
        self.state = state
        self.selections = {}
        self.interned = {
            selection_key(v): k for k, v in state.context.selections.items()
        }

    def selection(self, geometry, source, locator=None):
        record = {"geometry": plain(geometry)}
        if locator is not None:
            record["locator"] = plain(locator)
        fingerprint = selection_key(record)
        if fingerprint not in self.interned:
            key = f"selection_{len(self.interned) + 1:06d}"
            self.interned[fingerprint] = key
            self.selections[key] = record
        return dict(selection=self.interned[fingerprint], source=source)

    def ref(self, c):
        kind = c.key.kind.value
        if kind == "BODY":
            return {"body": c.key.owner}
        if kind == "PROFILE":
            return c.key.owner
        source = (
            {"type": "SketchReference", "reference": c.key.owner}
            if kind == "SKETCH_REFERENCE"
            else {"type": "Body", "body": c.key.owner}
        )
        return self.selection(c.geometry, source, c.metadata.get("locator"))

    def geometry(self, choice):
        tag = choice["tag"]
        v = choice["value"]
        if tag in TOKEN_KIND:
            g = plain(v.geometry)
            if g["type"] == "PlaneSurface":
                # Surface geometry supplies a deterministic normal and frame.
                origin = g.get("origin", g.get("location"))
                normal = g.get("normal", g.get("axis"))
                hint = g.get("x_axis")
                if hint is None:
                    n = unit(normal)
                    hint = np.eye(3)[int(np.argmin(np.abs(n)))]
                return plane_geometry(
                    dict(origin=xyz(origin), normal=xyz(normal), x_axis=xyz(hint))
                )
            return g
        if tag in CS_AXES:
            axis, _, _, sign = CS_AXES[tag]
            d = np.zeros(3)
            d[axis] = sign
            return dict(type="Line3D", start_point=point([0, 0, 0]), end_point=point(d))
        if tag == "<cplane>":
            return plane_geometry(v)
        if tag != "<caxis>":
            raise ValueError("reference_choice")
        o = xyz(v["origin"])
        d = unit(v["direction"])
        return dict(type="Line3D", start_point=point(o), end_point=point(o + d))

    def choice(self, c):
        if c["tag"] in TOKEN_KIND:
            return self.ref(c["value"])
        return self.selection(self.geometry(c), {"type": "ResolvedGeometry"})

    def combine(self, c):
        return dict(
            operation={
                "<new>": "NewBodyFeatureOperation",
                "<join>": "JoinFeatureOperation",
                "<cut>": "CutFeatureOperation",
                "<int>": "IntersectFeatureOperation",
            }[c["tag"]],
            participant_bodies=[self.ref(b) for b in c["value"].get("bodies", [])],
        )

    def side(self, c, index=0, revolve=False):
        tag = c["tag"]
        v = c["value"]
        if tag == "<ang>":
            return dict(
                type="AngleExtentDefinition",
                angle=parameter(v["angle"], "RevolveAngle"),
            )
        if tag == "<to>":
            # Runtime explicitly rejects this variant; do not pretend support.
            raise ValueError(
                "unsupported_variant:"
                + ("Revolve" if revolve else "Extrude")
                + ".ToEntityExtentDefinition"
            )
        out = dict(
            type="DistanceExtentDefinition"
            if tag == "<dist>"
            else "ThroughAllExtentDefinition",
            taper_angle=parameter(v.get("taper") or 0, "TaperAngle"),
        )
        if tag == "<dist>":
            out["distance"] = parameter(
                v["distance"], "AlongDistance" if index == 0 else "AgainstDistance"
            )
        direction = v.get("direction")
        if direction:
            out["direction"] = {
                "<pos>": "PositiveExtentDirection",
                "<neg>": "NegativeExtentDirection",
                "<both>": "BothExtentDirections",
            }[direction]
        return out

    def action(self, tree):
        tag = tree["tag"]
        v = tree["value"]
        f = {"type": OP_NAMES[tag]}
        refs = lambda values: [self.ref(x) for x in values]
        if tag == "<ss>":
            plane = self.geometry(v["plane"])
            if plane["type"] != "Plane3D":
                raise ValueError("selected_face_is_not_planar")
            if v["scale"] <= 0:
                raise ValueError("zero_sketch_scale")
            if v["plane"]["tag"] == "<cplane>":
                transform = frame(plane["origin"], plane["normal"], plane["x_axis"])
            else:
                transform = decode_cs(plane, scale=v["scale"], **v["placement"])
            profiles = {}
            next_p = len(self.state.context.profiles) + 1
            for pi, profile in enumerate(v["profiles"]):
                loops = []
                for li, loop in enumerate(profile["value"]["loops"]):
                    trees = loop["value"]["curves"]
                    geometries = []
                    for i, t in enumerate(trees):
                        next_tree = trees[(i + 1) % len(trees)]
                        nv = next_tree["value"]
                        start = nv.get("start", nv.get("poles", [None])[0])
                        g = curve(t, 2, start)
                        # Profiles are metric coordinates in the decoded Sketch frame.
                        for k in (
                            "start_point",
                            "end_point",
                            "center_point",
                            "mid_point",
                        ):
                            if k in g:
                                g[k] = point(xyz(g[k]) * v["scale"])
                        for k in ("control_points", "points"):
                            if k in g:
                                g[k] = [point(xyz(p) * v["scale"]) for p in g[k]]
                        for k in ("radius", "major_radius", "minor_radius"):
                            if k in g:
                                g[k] *= v["scale"]
                        geometries.append(g)
                    loops.append(
                        dict(
                            id=f"loop_{li + 1:06d}",
                            is_outer=li == 0,
                            profile_curves=geometries,
                        )
                    )
                profiles[f"profile_{next_p + pi:06d}"] = dict(
                    loops=loops, properties={}
                )
            references = {}
            next_r = len(self.state.context.references) + 1
            for ri, r in enumerate(v["references"]):
                data = r["value"]
                g = data["geometry"]
                if g["tag"] in ("<cplane>", "<caxis>"):
                    geometry = self.geometry(g)
                elif g["tag"] == "<pt>":
                    geometry = dict(type="Point3D", point=point(g["value"]["point"]))
                else:
                    geometry = curve(g, 3)
                reference = dict(
                    geometry=geometry,
                    roles=[
                        {
                            "<con>": "construction",
                            "<fi>": "feature_input",
                            "<proj>": "projected",
                        }[role]
                        for role in data["roles"]
                    ],
                )
                if data["projection"]:
                    reference.update(
                        source=self.ref(data["projection"]["source"]),
                        direction=point(unit(data["projection"]["direction"])),
                        mode="projected",
                    )
                references[f"reference_{next_r + ri:06d}"] = reference
            f.update(
                profiles=profiles,
                references=references,
                transform=transform,
                reference_plane=self.choice(v["plane"]),
            )
        elif tag in ("<se>", "<sr>", "<sw>", "<slo>"):
            f.update(self.combine(v["combine"]))
            f["cleanup"] = (
                "PreserveGeneratedTopology" if v["raw"] else "UnifySameDomain"
            )
            f["sections" if tag == "<slo>" else "profiles"] = refs(v["profiles"])
            if tag in ("<se>", "<sr>"):
                ext = v["extents"]
                mode = ext["tag"]
                data = ext["value"]
                revolve = tag == "<sr>"
                f["extent_type"] = {
                    "<one>": "OneSideFeatureExtentType",
                    "<two>": "TwoSidesFeatureExtentType",
                    "<sym>": "SymmetricFeatureExtentType",
                }[mode]
                f["extent_one"] = self.side(
                    {"tag": "<ang>" if revolve else "<dist>", "value": data}
                    if mode == "<sym>"
                    else data["first"],
                    revolve=revolve,
                )
                if mode == "<two>":
                    f["extent_two"] = self.side(data["second"], 1, revolve)
                if revolve:
                    f["axis"] = self.choice(v["axis"])
                else:
                    start = v["start"]
                    sv = start["value"]
                    f["start_extent"] = {
                        "type": {
                            "<base>": "ProfilePlaneStartDefinition",
                            "<offset>": "OffsetStartDefinition",
                            "<from>": "FromEntityStartDefinition",
                        }[start["tag"]]
                    }
                    if start["tag"] == "<from>":
                        raise ValueError(
                            "unsupported_variant:Extrude.FromEntityStartDefinition"
                        )
                    if start["tag"] == "<offset>":
                        f["start_extent"]["offset"] = parameter(
                            sv["value"], "StartOffset"
                        )
                    if v["twist"] is not None:
                        f["twist_angle"] = parameter(v["twist"], "TwistAngle")
            elif tag == "<sw>":
                f.update(
                    path=[
                        {**self.ref(p["entity"]), "is_opposed_to_entity": p["reverse"]}
                        for p in v["path"]
                    ],
                    orientation={
                        "<perp>": "PerpendicularOrientationType",
                        "<para>": "ParallelOrientationType",
                    }[v["orientation"]],
                    transition={
                        "<right>": "right",
                        "<round>": "round",
                        "<trf>": "transformed",
                    }[v["transition"]],
                )
            else:
                f["interpolation"] = {
                    "<smooth>": "SmoothLoftInterpolation",
                    "<ruled>": "RuledLoftInterpolation",
                }[v["interpolation"]]
        elif tag == "<sm>":
            p = self.geometry(v["plane"])
            f.update(
                input_entities={"bodies": refs(v["bodies"])},
                mirror_plane=frame(p["origin"], p["normal"], p["x_axis"]),
                is_combine=v["combine"] == "<yes>",
            )
        elif tag == "<sh>":
            f.update(
                input_entities={"bodies": refs(v["bodies"]), "faces": refs(v["faces"])},
                inside_thickness=parameter(v["inside"], "ShellThickness"),
                outside_thickness=parameter(v["outside"], "ShellThickness"),
                shell_type={"<sharp>": "Sharp", "<rounded>": "Rounded"}[v["style"]],
                is_tangent_chain=False,
            )
        elif tag == "<sf>":
            f.update(
                input_entities={"edges": refs(v["edges"])},
                radius=parameter(v["radius"], "FilletRadius"),
                edge_propagation="TangentChain",
            )
        elif tag == "<sc>":
            mode = v["tag"]
            v = v["value"]
            f.update(
                chamfer_type="EqualDistanceChamferType"
                if mode == "<eq>"
                else "TwoDistancesChamferType",
                edge_propagation="TangentChain",
            )
            if mode == "<eq>":
                f.update(
                    distance=parameter(v["distance"], "ChamferDistance"),
                    input_entities={"edges": refs(v["edges"])},
                )
            else:
                f.update(
                    distance_one=parameter(v["distance_one"], "ChamferDistance"),
                    distance_two=parameter(v["distance_two"], "ChamferDistance"),
                    input_entities={
                        "edge_sides": [
                            dict(
                                edge=self.ref(p["edge"]),
                                distance_one_face=self.ref(p["face"]),
                            )
                            for p in v["pairs"]
                        ]
                    },
                )
        elif tag == "<sb>":
            f.update(
                operation={
                    "<join>": "UnionBooleanOperation",
                    "<cut>": "CutBooleanOperation",
                    "<int>": "IntersectBooleanOperation",
                }[v["operation"]],
                target_bodies=refs(v["targets"]),
                tool_bodies=refs(v["tools"]),
                keep_tools=False,
                cleanup="PreserveGeneratedTopology" if v["raw"] else "UnifySameDomain",
            )
            if v["tolerance"] is not None:
                f["tolerance"] = parameter(v["tolerance"], "BooleanTolerance")
            if v["glue"]:
                f["glue"] = True
        elif tag == "<st>":
            t = v["transform"]
            data = t["value"]
            f["input_bodies"] = refs(v["bodies"])
            f["transform"] = (
                dict(type="TranslateTransform", vector=point(data["vector"]))
                if t["tag"] == "<move>"
                else dict(
                    type="RotateTransform",
                    axis=self.geometry(data["axis"]),
                    angle=parameter(data["angle"], "RotationAngle"),
                )
            )
        elif tag == "<spl>":
            f.update(
                input_body=self.ref(v["body"]),
                split_plane=self.geometry(v["plane"]),
                keep_top=v["keep"] != "<bottom>",
                keep_bottom=v["keep"] != "<top>",
            )
        return f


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
            valid, reason = _body_is_valid(shape)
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
