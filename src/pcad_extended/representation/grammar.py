"""Single v1.1 registry: visible syntax, semantic numbers, typed pointer groups."""

from dataclasses import dataclass
from pcad_extended.representation.numeric import quantize, dequantize

LABELS = tuple(
    "<" + s + ">"
    for s in """ss se sr sw slo sm sh sf sc sb st spl
sp sl cref end es em pedge pface pbody pprof pref ln arc cir ell ear nu pl pt caxis cplane kn uw w
xp xn yp yn zp zn cw ccw new join cut int yes no raw base offset from one two sym
dist thru to pos neg both tap tw ang ch eq td tol glue move rot perp para right
round trf ruled smooth rev sharp rounded top bottom all con fi proj
deg1 deg2 deg3 deg4 deg5 deg6 deg7""".split()
)
VOCABULARY = LABELS + tuple(f"BIN_{i}" for i in range(1024))
TOKEN_ID = {s: i for i, s in enumerate(VOCABULARY)}
POINTER_TOKENS = {
    "EDGE": "<pedge>",
    "FACE": "<pface>",
    "BODY": "<pbody>",
    "PROFILE": "<pprof>",
    "SKETCH_REFERENCE": "<pref>",
}
TOKEN_KIND = {v: k for k, v in POINTER_TOKENS.items()}
BANK_KINDS = tuple(POINTER_TOKENS)
FIELD_KINDS = {
    "AXIS": ("EDGE", "SKETCH_REFERENCE"),
    "PATH": ("EDGE", "SKETCH_REFERENCE"),
    "PROJECT_SOURCE": ("EDGE", "FACE", "SKETCH_REFERENCE"),
    "ENTITY": ("FACE", "SKETCH_REFERENCE"),
}
OP_NAMES = dict(
    zip(
        (
            "<ss>",
            "<se>",
            "<sr>",
            "<sw>",
            "<slo>",
            "<sm>",
            "<sh>",
            "<sf>",
            "<sc>",
            "<sb>",
            "<st>",
            "<spl>",
        ),
        (
            "Sketch",
            "ExtrudeFeature",
            "RevolveFeature",
            "SweepFeature",
            "LoftFeature",
            "MirrorFeature",
            "ShellFeature",
            "FilletFeature",
            "ChamferFeature",
            "BooleanFeature",
            "TransformFeature",
            "SplitFeature",
        ),
    )
)


def Q(*slots):
    return ("q", slots)


def V(prefix, axes="xyz"):
    return Q(*(prefix + "_" + a for a in axes))


def P(slot):
    return ("pointer", FIELD_KINDS.get(slot, (slot,)))


def R(**fields):
    return ("record", tuple(fields.items()))


def C(**branches):
    return ("choice", {"<" + k + ">": v for k, v in branches.items()})


def E(*labels):
    return ("enum", tuple("<" + s + ">" for s in labels))


def L(node, minimum=0, unordered=False):
    return ("list", node, minimum, unordered)


def S(slot, minimum=1):
    return L(P(slot), minimum)


def U(slot, minimum=1):
    return L(P(slot), minimum, True)


def optional(label, node=None):
    return ("optional", "<" + label + ">", node)


def N(name):
    return ("named", name)


EMPTY = R()
AXES = E("xp", "xn", "yp", "yn", "zp", "zn")
DEGREE = E(*(f"deg{i}" for i in range(1, 8)))
PLANE = R(origin=V("plane_origin"), normal=V("plane_normal"), x_axis=V("plane_x_axis"))
AXIS = R(origin=V("axis_origin"), direction=V("axis_direction"))


def choice_ref(kinds, constructor, node, world=False):
    return ("reference", kinds, constructor, node, world)


def nurbs(dim):
    return R(
        degree=DEGREE,
        poles=L(V("sketch_uv", "uv") if dim == 2 else V("position"), 1),
        knots=R(marker="<kn>", values=L(Q("nurbs_knot_value"), 1)),
        weights=C(uw=EMPTY, w=R(values=L(Q("nurbs_weight"), 1))),
    )


def curves(dim):
    coord = V("sketch_uv", "uv") if dim == 2 else V("position")
    normal = {} if dim == 2 else dict(normal=V("curve_normal"))
    return C(
        ln=R(start=coord, **({} if dim == 2 else dict(end=coord))),
        arc=R(
            start=coord,
            **(
                dict(sweep=Q("arc_sweep_angle"), winding=E("cw", "ccw"))
                if dim == 2
                else dict(mid=coord, end=coord)
            ),
        ),
        cir=R(center=coord, **normal, radius=Q("curve_radius")),
        ell=R(
            center=coord,
            **normal,
            major_axis=V("ellipse_major_axis", "xy" if dim == 2 else "xyz"),
            major_radius=Q("ellipse_major_radius"),
            minor_radius=Q("ellipse_minor_radius"),
        ),
        ear=R(
            center=coord,
            **normal,
            major_axis=V("ellipse_major_axis", "xy" if dim == 2 else "xyz"),
            major_radius=Q("ellipse_major_radius"),
            minor_radius=Q("ellipse_minor_radius"),
            start_angle=Q("ellipse_start_angle"),
            sweep=Q("arc_sweep_angle"),
        ),
        nu=nurbs(dim),
        pl=R(points=L(coord, 1)),
    )


CURVE2 = curves(2)
CURVE3 = curves(3)
REGISTRY = {
    "SketchPlaneChoice": choice_ref(("FACE",), "<cplane>", PLANE),
    "PlaneChoice": choice_ref(("FACE", "SKETCH_REFERENCE"), "<cplane>", PLANE),
    "AxisChoice": choice_ref(FIELD_KINDS["AXIS"], "<caxis>", AXIS, True),
    "EntityChoice": choice_ref(FIELD_KINDS["ENTITY"], "<cplane>", PLANE),
    "Profile": C(sp=R(loops=L(C(sl=R(curves=L(CURVE2, 1))), 1))),
    "CreateReferenceStep": C(
        cref=R(
            geometry=(
                "choice",
                {
                    **CURVE3[1],
                    "<cplane>": PLANE,
                    "<caxis>": AXIS,
                    "<pt>": R(point=V("position")),
                },
            ),
            roles=("roles",),
            projection=("projection",),
            end="<end>",
        )
    ),
    "Combine": C(
        new=EMPTY,
        join=R(bodies=S("BODY")),
        cut=R(bodies=S("BODY")),
        int=R(bodies=S("BODY")),
    ),
    "Start": C(base=EMPTY, offset=R(value=Q("extent_offset"))),
    "ExtrudeSide": C(
        dist=R(
            distance=Q("extrude_distance"),
            taper=optional("tap", Q("extrude_taper_angle")),
            direction=("optional_enum", ("<pos>", "<neg>")),
        ),
        thru=R(
            direction=E("pos", "neg", "both"),
            taper=optional("tap", Q("extrude_taper_angle")),
        ),
    ),
    "RevolveSide": C(ang=R(angle=Q("revolve_angle"))),
}
REGISTRY["ExtrudeExtents"] = C(
    one=R(first=N("ExtrudeSide")),
    two=R(first=N("ExtrudeSide"), second=N("ExtrudeSide")),
    sym=R(
        marker="<dist>",
        distance=Q("extrude_distance"),
        taper=optional("tap", Q("extrude_taper_angle")),
    ),
)
REGISTRY["RevolveExtents"] = C(
    one=R(first=N("RevolveSide")),
    two=R(first=N("RevolveSide"), second=N("RevolveSide")),
    sym=R(marker="<ang>", angle=Q("revolve_angle")),
)
REGISTRY["Action"] = C(
    ss=R(
        plane=N("SketchPlaneChoice"),
        placement=("sketch_placement",),
        scale=Q("sketch_local_scale"),
        profiles=L(N("Profile")),
        references=L(N("CreateReferenceStep")),
    ),
    se=R(
        profiles=S("PROFILE"),
        combine=N("Combine"),
        start=N("Start"),
        extents=N("ExtrudeExtents"),
        twist=optional("tw", Q("twist_angle")),
        raw=optional("raw"),
    ),
    sr=R(
        profiles=S("PROFILE"),
        axis=N("AxisChoice"),
        combine=N("Combine"),
        extents=N("RevolveExtents"),
        raw=optional("raw"),
    ),
    sw=R(
        profiles=S("PROFILE"),
        path=L(R(entity=P("PATH"), reverse=optional("rev")), 1),
        orientation=E("perp", "para"),
        transition=E("right", "round", "trf"),
        combine=N("Combine"),
        raw=optional("raw"),
    ),
    slo=R(
        profiles=L(P("PROFILE"), 1),
        interpolation=E("smooth", "ruled"),
        combine=N("Combine"),
        raw=optional("raw"),
    ),
    sm=R(bodies=S("BODY"), plane=N("PlaneChoice"), combine=E("yes", "no")),
    sh=R(
        bodies=S("BODY", 0),
        faces=S("FACE", 0),
        inside=Q("shell_inside_thickness"),
        outside=Q("shell_outside_thickness"),
        style=E("sharp", "rounded"),
    ),
    sf=R(radius=Q("fillet_radius"), edges=U("EDGE")),
    sc=C(
        eq=R(distance=Q("chamfer_distance"), edges=U("EDGE")),
        td=R(
            distance_one=Q("chamfer_distance_one"),
            distance_two=Q("chamfer_distance_two"),
            pairs=L(R(edge=P("EDGE"), face=P("FACE")), 1),
        ),
    ),
    sb=R(
        operation=E("join", "cut", "int"),
        targets=("boolean_list", "targets"),
        tools=("boolean_list", "tools"),
        tolerance=optional("tol", Q("boolean_tolerance")),
        glue=optional("glue"),
        raw=optional("raw"),
    ),
    st=R(
        bodies=S("BODY"),
        transform=C(
            move=R(vector=V("transform_translation")),
            rot=R(axis=N("AxisChoice"), angle=Q("transform_rotation_angle")),
        ),
    ),
    spl=R(body=P("BODY"), plane=N("PlaneChoice"), keep=E("top", "bottom", "all")),
)
REGISTRY["End"] = "<em>"


@dataclass(frozen=True)
class Decision:
    category: str
    choices: tuple = ()
    slot: str | None = None
    group: tuple | None = None
    field: tuple = ()


def plane_field(field):
    return tuple(field) in (("<ss>", "plane"), ("<sm>", "plane"), ("<spl>", "plane"))


def bank_name(slot, field=()):
    if slot not in BANK_KINDS:
        raise ValueError("unknown_pointer_type:" + slot)
    return slot


def key_allowed(slot, key, field=()):
    return key.get("kind") == slot


class ParseError(ValueError):
    pass


def boolean_list(field, context):
    # CRS permits tools-only Union, but a Union still needs at least one body.
    if field == "targets":
        return S("BODY", 0 if context["operation"] == "<join>" else 1)
    return S(
        "BODY", 1 if context["operation"] == "<join>" and not context["targets"] else 0
    )


def sketch_placement(context):
    if context["plane"]["tag"] == "<cplane>":
        return EMPTY
    return R(
        direction=AXES,
        origin=Q("sketch_cs_origin_a", "sketch_cs_origin_b"),
        offset=Q("sketch_cs_offset"),
        rotation=Q("sketch_cs_rotation"),
    )


def production(node, context=None, path=(), group=None):
    if isinstance(node, str):
        yield Decision("label", (node,))
        return node
    kind = node[0]
    if kind == "sketch_placement":
        return (yield from production(sketch_placement(context), context, path, group))
    if kind == "boolean_list":
        return (
            yield from production(boolean_list(node[1], context), context, path, group)
        )
    if kind == "named":
        return (yield from production(REGISTRY[node[1]], context, path, group))
    if kind == "q":
        values = []
        for slot in node[1]:
            values.append((yield Decision("numeric", slot=slot, field=path)))
        return values[0] if len(values) == 1 else values
    if kind == "pointer":
        tag = yield Decision("label", tuple(POINTER_TOKENS[k] for k in node[1]))
        return (
            yield Decision("pointer", slot=TOKEN_KIND[tag], group=group, field=path)
        )
    if kind == "enum":
        return (yield Decision("label", node[1]))
    if kind == "choice":
        tag = yield Decision("label", tuple(node[1]))
        return {
            "tag": tag,
            "value": (
                yield from production(node[1][tag], context, (*path, tag), group)
            ),
        }
    if kind == "record":
        result = {}
        for field, child in node[1]:
            result[field] = yield from production(child, result, (*path, field), group)
        return result
    if kind == "list":
        items = []
        while True:
            tag = yield Decision("peek", ("<end>",))
            if tag == "<end>":
                yield Decision("label", ("<end>",))
                if len(items) < node[2]:
                    raise ParseError("empty_required_list")
                return items
            items.append(
                (
                    yield from production(
                        node[1],
                        context,
                        (*path, len(items)),
                        path if node[3] else group,
                    )
                )
            )
    if kind == "optional":
        tag = yield Decision("peek", (node[1],))
        if tag != node[1]:
            return False if node[2] is None else None
        yield Decision("label", (node[1],))
        return (
            True
            if node[2] is None
            else (yield from production(node[2], context, path, group))
        )
    if kind == "optional_enum":
        tag = yield Decision("peek", node[1])
        return (yield Decision("label", node[1])) if tag in node[1] else None
    if kind == "reference":
        pointers = tuple(POINTER_TOKENS[k] for k in node[1])
        tag = yield Decision(
            "label", pointers + (node[2],) + (AXES[1] if node[4] else ())
        )
        if tag in pointers:
            return {
                "tag": tag,
                "value": (yield Decision("pointer", slot=TOKEN_KIND[tag], field=path)),
            }
        if tag == node[2]:
            return {
                "tag": tag,
                "value": (yield from production(node[3], context, path, group)),
            }
        return {"tag": tag, "value": {}}
    if kind == "roles":
        roles = []
        allowed = ("<con>", "<fi>", "<proj>")
        while True:
            tag = yield Decision("peek", allowed)
            if tag not in allowed:
                break
            roles.append((yield Decision("label", allowed)))
        if not roles or roles != sorted(set(roles), key=allowed.index):
            raise ParseError("invalid_reference_roles")
        return roles
    if kind == "projection":
        if "<proj>" in context["roles"]:
            return (
                yield from production(
                    R(source=P("PROJECT_SOURCE"), direction=V("projection_direction")),
                    context,
                    path,
                    group,
                )
            )
        return None
    raise AssertionError(node)


def stream(terminal=False):
    result = yield from production(N("End" if terminal else "Action"))
    if not terminal:
        yield Decision("label", ("<es>",))
    return result


def parse(tokens, selected, *, terminal=False, bind=None):
    gen = stream(terminal)
    decision = next(gen)
    pos = 0
    events = []
    used = set()
    try:
        while True:
            if decision.category == "pointer":
                pointer_pos = pos - 1
                if pointer_pos not in selected:
                    raise ParseError(f"missing_pointer:{pointer_pos}")
                key = selected[pointer_pos]
                used.add(pointer_pos)
                if not key_allowed(decision.slot, key, decision.field):
                    raise ParseError("typed_pointer_key_mismatch")
                value = bind(decision.slot, key, decision.field) if bind else key
                events.append(
                    dict(
                        position=pointer_pos,
                        slot=decision.slot,
                        key=key,
                        field=list(decision.field),
                        group=list(decision.group)
                        if decision.group is not None
                        else None,
                    )
                )
            else:
                if pos >= len(tokens):
                    raise ParseError(f"incomplete:{decision}")
                token = tokens[pos]
                if decision.category == "peek":
                    value = token
                elif decision.category == "numeric":
                    value = dequantize(token, decision.slot)
                    pos += 1
                else:
                    if token not in decision.choices:
                        raise ParseError(f"expected:{decision.choices}:got:{token}")
                    value = token
                    pos += 1
            decision = gen.send(value)
    except StopIteration as done:
        if pos != len(tokens) or used != set(selected):
            raise ParseError("trailing_tokens_or_pointer_bindings")
        for i, event in enumerate(events):
            group = event["group"]
            remaining = (
                [e["key"] for e in events[i:] if e["group"] == group]
                if group is not None
                else [event["key"]]
            )
            event["positive_keys"] = []
            for key in remaining:
                if key not in event["positive_keys"]:
                    event["positive_keys"].append(key)
        return done.value, events


def emit(node, value, tokens, selected, context=None):
    if isinstance(node, str):
        tokens.append(node)
        return
    kind = node[0]
    if kind == "sketch_placement":
        return emit(sketch_placement(context), value, tokens, selected, context)
    if kind == "boolean_list":
        return emit(boolean_list(node[1], context), value, tokens, selected, context)
    if kind == "named":
        return emit(REGISTRY[node[1]], value, tokens, selected, context)
    if kind == "q":
        values = [value] if len(node[1]) == 1 else value
        if len(values) != len(node[1]):
            raise ValueError("numeric_arity")
        tokens.extend(quantize(x, slot) for x, slot in zip(values, node[1]))
        return
    if kind == "pointer":
        if value["kind"] not in node[1]:
            raise ValueError("typed_pointer_field_mismatch")
        selected[len(tokens)] = value
        tokens.append(POINTER_TOKENS[value["kind"]])
        return
    if kind == "enum":
        if value not in node[1]:
            raise ValueError("enum")
        tokens.append(value)
        return
    if kind == "record":
        if set(value) - {k for k, _ in node[1]}:
            raise ValueError("unrepresented_fields")
        for field, child in node[1]:
            emit(child, value.get(field), tokens, selected, value)
        return
    if kind == "choice":
        tag = value["tag"]
        tokens.append(tag)
        emit(node[1][tag], value["value"], tokens, selected, context)
        return
    if kind == "list":
        if len(value) < node[2]:
            raise ValueError("empty_required_list")
        if node[3] and len({str(v) for v in value}) != len(value):
            raise ValueError("duplicate_unordered_target")
        for item in value:
            emit(node[1], item, tokens, selected, context)
        tokens.append("<end>")
        return
    if kind == "optional":
        if value is None or value is False:
            return
        tokens.append(node[1])
        if node[2] is not None:
            emit(node[2], value, tokens, selected, context)
        return
    if kind == "optional_enum":
        if value is not None:
            emit(("enum", node[1]), value, tokens, selected, context)
        return
    if kind == "reference":
        tag = value["tag"]
        tokens.append(tag)
        if tag in TOKEN_KIND:
            if TOKEN_KIND[tag] not in node[1]:
                raise ValueError("typed_pointer_field_mismatch")
            selected[len(tokens) - 1] = value["value"]
        elif tag == node[2]:
            emit(node[3], value["value"], tokens, selected, context)
        elif not node[4] or tag not in AXES[1]:
            raise ValueError("invalid_reference_branch")
        return
    if kind == "roles":
        tokens.extend(value)
        return
    if kind == "projection":
        if "<proj>" in context["roles"]:
            emit(
                R(source=P("PROJECT_SOURCE"), direction=V("projection_direction")),
                value,
                tokens,
                selected,
            )
        elif value is not None:
            raise ValueError("projection_without_role")
        return
    raise AssertionError(node)


def encode(tree=None, *, terminal=False):
    tokens = []
    selected = {}
    emit(N("End" if terminal else "Action"), tree, tokens, selected)
    if not terminal:
        tokens.append("<es>")
    decoded, events = parse(tokens, selected, terminal=terminal)
    ids = [len(LABELS) + t if type(t) is int else TOKEN_ID[t] for t in tokens]
    spans = []
    if not terminal and tree["tag"] == "<ss>":
        starts = [i for i, t in enumerate(tokens) if t == "<cref>"]
        for start, ref in zip(starts, tree["value"]["references"]):
            segment = []
            emit(N("CreateReferenceStep"), ref, segment, {})
            spans.append(
                dict(
                    kind="CreateReference",
                    start=start,
                    end=start + len(segment),
                    available_after="SketchCommit",
                )
            )
    return dict(
        value_ids=ids,
        pointer_values=align_pointers(ids, selected),
        pointer_targets=events,
        vector_substeps=spans,
    ), decoded


def tokens_from_ids(ids):
    result = []
    for i in ids:
        if type(i) is not int or not 0 <= i < len(VOCABULARY):
            raise ParseError("invalid_token_id")
        result.append(LABELS[i] if i < len(LABELS) else i - len(LABELS))
    return result


POINTER_NA = "NA"


def align_pointers(ids, selected):
    values = [selected.get(i, POINTER_NA) for i in range(len(ids))]
    if pointer_selections(ids, values) != selected:
        raise ParseError("pointer_position_out_of_range")
    return values


def pointer_selections(ids, values):
    if len(ids) != len(values):
        raise ParseError("pointer_lane_length_mismatch")
    selected = {}
    tokens = tokens_from_ids(ids)
    for i, (token, value) in enumerate(zip(tokens, values)):
        if token in TOKEN_KIND:
            if not isinstance(value, dict):
                raise ParseError("typed_pointer_requires_matching_candidate")
            selected[i] = value
        elif value != POINTER_NA:
            raise ParseError("non_pointer_requires_na")
    parse(tokens, selected, terminal=tokens == ["<em>"])
    return selected
