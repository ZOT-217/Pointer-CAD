"""Certified CRS fields → frozen grammar trees. Reuse identity proofs only."""

import numpy as np
from pcad_extended.representation.geometry_codec import (
    tagged as T,
    curve_tree,
    xyz,
    unit,
    encode_cs,
)
from pcad_extended.execution.datum_frame import model_datum
from pcad_extended.representation.grammar import OP_NAMES, POINTER_TOKENS


def key(kind, owner, index=0):
    return dict(kind=kind, owner=owner, local_index=index)


def choice(tag, value):
    return dict(tag=tag, value=value)


class Encoder:
    def __init__(self, document, normalization, bindings):
        self.doc = document
        self.normalization = normalization
        self.targets = {
            r["source"]["json_path"]: r["target_candidate"]
            for r in bindings.get("pointer_targets", [])
        }
        # Current admitted Native execution identities, indexed only by CRS use-site.
        for row in bindings.get("selections", []):
            if row.get("execution_candidate"):
                self.targets[row["json_path"]] = row["execution_candidate"]

    def pointer(self, value, path, kind):
        if kind == "BODY":
            return key("BODY", value["body"])
        if kind == "PROFILE":
            return key("PROFILE", value)
        source = value["source"]
        typ = source["type"]
        if typ == "WorldDatum":
            raise ValueError("unsupported_variant:WorldDatum_pointer")
        if typ == "SketchReference":
            return key("SKETCH_REFERENCE", source["reference"])
        if typ == "ResolvedGeometry":
            raise ValueError("unsupported_variant:direct_" + kind)
        return self.body_candidate(path, kind)

    def body_candidate(self, path, kind):
        if path not in self.targets:
            raise ValueError("missing_certified_candidate_identity:" + path)
        return self.targets[path]

    def direct(self, g):
        if g["type"] in ("Plane3D", "PlaneSurface"):
            return T(
                "cplane",
                origin=xyz(g["origin"]).tolist(),
                normal=unit(g["normal"]).tolist(),
                x_axis=unit(g["x_axis"]).tolist(),
            )
        if g["type"] == "Line3D":
            return T(
                "caxis",
                origin=xyz(g["start_point"]).tolist(),
                direction=unit(xyz(g["end_point"]) - xyz(g["start_point"])).tolist(),
            )
        raise ValueError("unsupported_variant:direct_reference:" + g["type"])

    def reference(self, use, path, kind):
        source = use["source"]["type"]
        if source == "ResolvedGeometry" or (
            source == "SketchReference" and path.endswith(".reference_plane")
        ):
            return self.direct(self.doc["selections"][use["selection"]]["geometry"])
        if source == "WorldDatum":
            if kind != "PLANE" or not path.endswith(".reference_plane"):
                raise ValueError(
                    "unsupported_variant:WorldDatum_outside_Sketch_PlaneChoice"
                )
            from cadquery2crs.crs.geometry.selection import geometry_equivalent

            name = use["source"]["name"]
            geometry = self.doc["selections"][use["selection"]]["geometry"]
            if not geometry_equivalent(
                geometry, model_datum(name, self.normalization["global"])
            ):
                raise ValueError("normalization:WorldDatum_geometry_mismatch:" + name)
            return self.direct(geometry)
        candidate = self.pointer(use, path, kind)
        return choice(POINTER_TOKENS[candidate["kind"]], candidate)

    def combine(self, f):
        tag = {
            "NewBodyFeatureOperation": "new",
            "JoinFeatureOperation": "join",
            "CutFeatureOperation": "cut",
            "IntersectFeatureOperation": "int",
        }[f["operation"]]
        bodies = [key("BODY", b["body"]) for b in f["participant_bodies"]]
        if tag == "new" and bodies:
            raise ValueError("unsupported_variant:NewBody.participants")
        return T(tag, **({"bodies": bodies} if tag != "new" else {}))

    def side(self, e, path):
        kind = e["type"]

        def v(name):
            return float(e[name]["value"])

        if kind == "AngleExtentDefinition":
            return T("ang", angle=v("angle"))
        if kind == "ToEntityExtentDefinition":
            raise ValueError("unsupported_variant:ToEntityExtentDefinition")
        data = {"taper": v("taper_angle") or None}
        if e.get("direction"):
            data["direction"] = {
                "PositiveExtentDirection": "<pos>",
                "NegativeExtentDirection": "<neg>",
                "BothExtentDirections": "<both>",
            }[e["direction"]]
        if kind == "DistanceExtentDefinition":
            return T("dist", distance=v("distance"), **data)
        if kind == "ThroughAllExtentDefinition":
            return T("thru", **data)
        raise ValueError("unsupported_variant:extent:" + kind)

    def action(self, fid):
        f = self.doc["features"][fid]
        path = "$.features." + fid
        tag = next(t for t, name in OP_NAMES.items() if name == f["type"])
        v = {}

        def pointer(value, field, kind):
            return self.pointer(value, path + "." + field, kind)

        def refs(values, field, kind):
            return [pointer(x, f"{field}[{i}]", kind) for i, x in enumerate(values)]

        def ref(value, field, kind):
            return self.reference(value, path + "." + field, kind)

        def num(name):
            return float(f[name]["value"])

        if tag == "<ss>":
            plane = self.doc["selections"][f["reference_plane"]["selection"]][
                "geometry"
            ]
            if plane["type"] not in ("Plane3D", "PlaneSurface"):
                raise ValueError(
                    "unsupported_variant:Sketch.nonplanar_reference:" + plane["type"]
                )
            plane_choice = ref(f["reference_plane"], "reference_plane", "PLANE")
            scale = self.normalization["sketches"][fid]["scale_global"]
            if plane_choice["tag"] == "<cplane>":
                # Explicit planes describe the actual Sketch frame, not its
                # former support plane. No second frame is transmitted.
                transform = f["transform"]
                plane_choice = T(
                    "cplane",
                    origin=xyz(transform["origin"]).tolist(),
                    normal=unit(transform["z_axis"]).tolist(),
                    x_axis=unit(transform["x_axis"]).tolist(),
                )
                placement = {}
            else:
                placement = encode_cs(plane, f["transform"], scale)
                placement.pop("scale")
            v.update(plane=plane_choice, placement=placement, scale=scale)
            profiles = []
            for profile in f["profiles"].values():
                if (
                    not profile["loops"]
                    or not profile["loops"][0]["is_outer"]
                    or any(loop["is_outer"] for loop in profile["loops"][1:])
                ):
                    raise ValueError("unsupported_variant:noncanonical_loop_order")
                loops = []
                for loop in profile["loops"]:
                    curves = loop["profile_curves"]
                    # Endpoint omission is valid only for actually connected source loops.
                    for i, g in enumerate(curves):
                        if g["type"] in ("Line3D", "Arc3D"):
                            nxt = curves[(i + 1) % len(curves)]
                            start = nxt.get(
                                "start_point", (nxt.get("control_points") or [None])[0]
                            )
                            if (
                                start is None
                                or np.linalg.norm(xyz(g["end_point"]) - xyz(start))
                                > 1e-7
                            ):
                                raise ValueError(
                                    "unsupported_variant:unshared_loop_endpoint"
                                )
                    loops.append(T("sl", curves=[curve_tree(g, 2) for g in curves]))
                profiles.append(T("sp", loops=loops))
            references = []
            for rid, r in f["references"].items():
                g = r["geometry"]
                if g["type"] == "Point3D":
                    geometry = T("pt", point=xyz(g["point"]).tolist())
                elif g["type"] == "Plane3D":
                    geometry = self.direct(g)
                else:
                    geometry = curve_tree(g, 3)
                roles = [
                    token
                    for role, token in [
                        ("construction", "<con>"),
                        ("feature_input", "<fi>"),
                        ("projected", "<proj>"),
                    ]
                    if role in r["roles"]
                ]
                if len(roles) != len(r["roles"]):
                    raise ValueError("unsupported_variant:reference_roles")
                projection = None
                if "projected" in r["roles"]:
                    if r["mode"] != "projected":
                        raise ValueError(
                            "unsupported_variant:projection_mode:" + r["mode"]
                        )
                    projection = dict(
                        source=pointer(
                            r["source"], f"references.{rid}.source", "PROJECT_SOURCE"
                        ),
                        direction=unit(r["direction"]).tolist(),
                    )
                references.append(
                    T("cref", geometry=geometry, roles=roles, projection=projection)
                )
            v.update(profiles=profiles, references=references)
        elif tag in ("<se>", "<sr>", "<sw>", "<slo>"):
            field = "sections" if tag == "<slo>" else "profiles"
            v.update(
                profiles=refs(f[field], field, "PROFILE"),
                combine=self.combine(f),
                raw=f["cleanup"] == "PreserveGeneratedTopology",
            )
            if tag in ("<se>", "<sr>"):
                mode = {
                    "OneSideFeatureExtentType": "one",
                    "TwoSidesFeatureExtentType": "two",
                    "SymmetricFeatureExtentType": "sym",
                    "OneSideToEntityFeatureExtentType": "one",
                    "TwoSidesToEntityFeatureExtentType": "two",
                }[f["extent_type"]]
                first = self.side(f["extent_one"], path + ".extent_one")
                if mode == "sym":
                    data = first["value"].copy()
                    if data.get("direction") is not None:
                        raise ValueError("unsupported_variant:symmetric_direction")
                else:
                    data = {"first": first}
                    if mode == "two":
                        data["second"] = self.side(
                            f["extent_two"], path + ".extent_two"
                        )
                v["extents"] = T(mode, **data)
                if tag == "<sr>":
                    v["axis"] = ref(f["axis"], "axis", "AXIS")
                else:
                    s = f["start_extent"]
                    st = s["type"]
                    if st == "ProfilePlaneStartDefinition":
                        start = T("base")
                    elif st == "OffsetStartDefinition":
                        start = T("offset", value=s["offset"]["value"])
                    elif st == "FromEntityStartDefinition":
                        raise ValueError(
                            "unsupported_variant:Extrude.FromEntityStartDefinition"
                        )
                    else:
                        raise ValueError("unsupported_variant:start:" + st)
                    v.update(
                        start=start,
                        twist=num("twist_angle") if "twist_angle" in f else None,
                    )
            elif tag == "<sw>":
                v.update(
                    path=[
                        dict(
                            entity=pointer(p, f"path[{i}]", "PATH"),
                            reverse=p["is_opposed_to_entity"],
                        )
                        for i, p in enumerate(f["path"])
                    ],
                    orientation={
                        "PerpendicularOrientationType": "<perp>",
                        "ParallelOrientationType": "<para>",
                    }[f["orientation"]],
                    transition={
                        "right": "<right>",
                        "round": "<round>",
                        "transformed": "<trf>",
                    }[f.get("transition", "right")],
                )
            else:
                v["interpolation"] = {
                    "SmoothLoftInterpolation": "<smooth>",
                    "RuledLoftInterpolation": "<ruled>",
                }[f["interpolation"]]
        elif tag == "<sm>":
            v.update(
                bodies=refs(
                    f["input_entities"]["bodies"], "input_entities.bodies", "BODY"
                ),
                plane=T(
                    "cplane",
                    origin=xyz(f["mirror_plane"]["origin"]).tolist(),
                    normal=xyz(f["mirror_plane"]["z_axis"]).tolist(),
                    x_axis=xyz(f["mirror_plane"]["x_axis"]).tolist(),
                ),
                combine="<yes>" if f["is_combine"] else "<no>",
            )
        elif tag == "<sh>":
            if f["is_tangent_chain"]:
                raise ValueError("unsupported_variant:Shell.tangent_chain")
            v.update(
                bodies=refs(
                    f["input_entities"]["bodies"], "input_entities.bodies", "BODY"
                ),
                faces=refs(
                    f["input_entities"]["faces"], "input_entities.faces", "FACE"
                ),
                inside=num("inside_thickness"),
                outside=num("outside_thickness"),
                style={"Sharp": "<sharp>", "Rounded": "<rounded>"}[f["shell_type"]],
            )
        elif tag in ("<sf>", "<sc>"):
            if f["edge_propagation"] != "TangentChain":
                raise ValueError("unsupported_variant:edge_propagation")
            if tag == "<sf>":
                v.update(
                    radius=num("radius"),
                    edges=refs(
                        f["input_entities"]["edges"], "input_entities.edges", "EDGE"
                    ),
                )
            elif f["chamfer_type"] == "EqualDistanceChamferType":
                v = T(
                    "eq",
                    distance=num("distance"),
                    edges=refs(
                        f["input_entities"]["edges"], "input_entities.edges", "EDGE"
                    ),
                )
            elif f["chamfer_type"] == "TwoDistancesChamferType":
                v = T(
                    "td",
                    distance_one=num("distance_one"),
                    distance_two=num("distance_two"),
                    pairs=[
                        dict(
                            edge=pointer(
                                p["edge"],
                                f"input_entities.edge_sides[{i}].edge",
                                "EDGE",
                            ),
                            face=pointer(
                                p["distance_one_face"],
                                f"input_entities.edge_sides[{i}].distance_one_face",
                                "FACE",
                            ),
                        )
                        for i, p in enumerate(f["input_entities"]["edge_sides"])
                    ],
                )
            else:
                raise ValueError("unsupported_variant:chamfer_type")
        elif tag == "<sb>":
            if f["keep_tools"]:
                raise ValueError("unsupported_variant:Boolean.keep_tools")
            v.update(
                operation={
                    "UnionBooleanOperation": "<join>",
                    "CutBooleanOperation": "<cut>",
                    "IntersectBooleanOperation": "<int>",
                }[f["operation"]],
                targets=refs(f["target_bodies"], "target_bodies", "BODY"),
                tools=refs(f["tool_bodies"], "tool_bodies", "BODY"),
                raw=f["cleanup"] == "PreserveGeneratedTopology",
                glue=f.get("glue", False),
                tolerance=num("tolerance") if "tolerance" in f else None,
            )
        elif tag == "<st>":
            t = f["transform"]
            v["bodies"] = refs(f["input_bodies"], "input_bodies", "BODY")
            v["transform"] = (
                T("move", vector=xyz(t["vector"]).tolist())
                if t["type"] == "TranslateTransform"
                else T("rot", axis=self.direct(t["axis"]), angle=t["angle"]["value"])
            )
        elif tag == "<spl>":
            if not f["keep_top"] and not f["keep_bottom"]:
                raise ValueError("invalid_split_keep")
            v.update(
                body=pointer(f["input_body"], "input_body", "BODY"),
                plane=self.direct(f["split_plane"]),
                keep="<all>"
                if f["keep_top"] and f["keep_bottom"]
                else "<top>"
                if f["keep_top"]
                else "<bottom>",
            )
        return choice(tag, v)

    def terminal(self):
        return "<em>"
