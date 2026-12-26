"""Lower parsed PCAD actions and their pointers into CRS fields."""

import numpy as np
from cadquery2crs.crs.geometry.selection import selection_key
from pcad_extended.execution.state import plain
from pcad_extended.representation.grammar import OP_NAMES, TOKEN_KIND
from pcad_extended.representation.geometry_codec import (
    point,
    xyz,
    unit,
    frame,
    decode_cs,
    curve,
    plane_geometry,
    CS_AXES,
)


def parameter(value, role):
    return dict(type="ModelParameter", value=float(value), role=role)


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

        def refs(values):
            return [self.ref(x) for x in values]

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
