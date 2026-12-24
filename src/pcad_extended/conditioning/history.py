"""One committed action summary followed by its actual, role-labelled selections."""

from dataclasses import dataclass
import math

from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.representation.grammar import (
    LABELS,
    TOKEN_ID,
    parse,
    pointer_selections,
    tokens_from_ids,
)

ROLES = (
    "plane",
    "references",
    "profiles",
    "axis",
    "combine",
    "path",
    "reverse_path",
    "bodies",
    "faces",
    "edges",
    "edge",
    "face",
    "targets",
    "tools",
    "body",
)
# Scalar slots are ordered by the grammar. Optional scalars occupy a slot even when absent.
MAX_VALUES = 16
SUMMARY_SIZE = len(LABELS) + MAX_VALUES * 2 + 3


@dataclass(frozen=True)
class Committed:
    operation: int
    attributes: tuple
    objects: tuple
    profiles: int
    references: int


def object_role(event, fields):
    path = event["field"][1:]
    role = path[0]
    if role == "path" and fields["path"][path[1]]["reverse"]:
        role = "reverse_path"
    elif role in ("<td>", "<eq>", "transform"):
        role = path[-1] if role != "<eq>" else "edges"
    return ROLES.index(role)


def committed(ids, pointer_values, body_outputs):
    tree, events = parse(tokens_from_ids(ids), pointer_selections(ids, pointer_values))
    fields = tree["value"]
    profiles = references = 0
    if tree["tag"] == "<ss>":
        profiles, references = len(fields["profiles"]), len(fields["references"])
    flags = [0.0] * len(LABELS)
    numbers = []

    def visit(v):
        if isinstance(v, dict):
            if (
                "kind" in v
            ):  # Candidate identities go into object tokens, never into parameters.
                return
            for name, item in v.items():
                if name in (
                    "profiles",
                    "references",
                    "path",
                    "pairs",
                    "edges",
                    "faces",
                    "bodies",
                    "targets",
                    "tools",
                ):
                    continue
                if name in ("raw", "glue"):
                    flags[TOKEN_ID[f"<{name}>"]] = float(item)
                elif item is None and name == "direction":
                    continue
                else:
                    visit(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                visit(item)
        elif isinstance(v, str):
            flags[TOKEN_ID[v]] = 1.0
        elif v is None:
            numbers.extend((0.0, 0.0))
        else:
            numbers.extend((math.asinh(v), 1.0))

    visit(fields)
    if len(numbers) > 2 * MAX_VALUES:
        raise ValueError("history_scalar_slots_exceeded")
    counts = [math.log1p(n) for n in (body_outputs, profiles, references)]
    attributes = flags + numbers + [0.0] * (2 * MAX_VALUES - len(numbers)) + counts
    objects = tuple((object_role(e, fields), key_string(e["key"])) for e in events)
    return Committed(ids[0], tuple(attributes), objects, profiles, references)


def attach_prefix(snapshot, history):
    """Only active solids and the trailing run of Sketch steps are visible as current."""
    if len(history) != snapshot["step_index"]:
        raise ValueError("history_step_mismatch")
    banks = snapshot["candidate_banks"]
    by_owner = {b: [] for b in snapshot["active_bodies"]}
    for kind in ("BODY", "FACE", "EDGE"):
        for key in banks[kind]:
            if key["owner"] in by_owner:
                by_owner[key["owner"]].append(key_string(key))
    current = [k for group in by_owner.values() for k in group]
    sketches = []
    pending = 0
    for step in history:
        if step.operation == TOKEN_ID["<ss>"]:
            sketches.append((step.profiles, step.references))
            pending += 1
        else:
            pending = 0
    profiles = iter(banks["PROFILE"])
    references = iter(banks["SKETCH_REFERENCE"])
    groups = []
    for i, (np, nr) in enumerate(sketches):
        keys = [key_string(next(profiles)) for _ in range(np)]
        keys.extend(key_string(next(references)) for _ in range(nr))
        if i >= len(sketches) - pending:
            current.extend(keys)
        groups.append(tuple(k[1] for k in keys))
    if next(profiles, None) or next(references, None):
        raise ValueError("sketch_bank_count_mismatch")
    snapshot.update(
        committed=tuple(history),
        current_keys=current,
        sketch_groups=groups,
        extra_tokens=len(current) + sum(1 + len(h.objects) for h in history),
    )
