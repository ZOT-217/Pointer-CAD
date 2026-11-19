#!/usr/bin/env python3
"""Persistent Python 3.11 CAD side of a pointer/0.3 free-running request.

The worker owns all OCC objects.  Its JSON-line protocol transfers grammar
decisions and CandidateKeys; Native tensors cross the local boundary through
the existing prepared-snapshot format in a worker-owned temporary directory.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping

_b3_source = os.environ.get("POINTER_V06_B3_SOURCE")
if _b3_source:
    sys.path.insert(0, str(Path(_b3_source).resolve() / "src"))

from cadquery2crs.adapters.pointercad.stage2_brep import write_native_snapshot
from cadquery2crs.crs.contexts import ReconstructionContext
from cadquery2crs.crs.errors import (
    CRSValidationError,
    SelectionResolutionError,
    UnsupportedFeatureVariant,
)
from cadquery2crs.crs.features import REGISTRY
from cadquery2crs.crs.geometry.frame import active_bbox
from cadquery2crs.crs.geometry.selection import selection_key, world_datum_geometry
from cadquery2crs.crs.reconstruction import _body_is_valid, execute_feature
from cadquery2crs.crs.types import SCHEMA_VERSION
from cadquery2crs.crs.validation import document_v07_from_dict
from cadquery2crs.neural_extrude_v01 import _CausalSnapshotView
from cadquery2crs.representation import get_profile
from cadquery2crs.representation.bindings_v02 import (
    BoundCandidateV02,
    CausalBankV02,
    CausalBindingsV02,
    PointerBindingV02,
)
from cadquery2crs.representation.codecs.base import geometry as typed_geometry
from cadquery2crs.representation.decoder_v01 import CausalCadState
from cadquery2crs.representation.geometry_parser_v02 import PointerParseError
from cadquery2crs.representation.grammar_v03 import GRAMMAR_INVENTORY, MARKER_KINDS
from cadquery2crs.representation.ir import (
    Action,
    BodySource,
    BodyTarget,
    BoolArg,
    CurveArg,
    EnumArg,
    ExtentArg,
    FrameArg,
    GeometryArg,
    ListArg,
    OpCode,
    ParameterArg,
    PlaneArg,
    Point3D,
    ProfileGeometry,
    ProfileTarget,
    RecordArg,
    RefArg,
    RefKind,
    ResolvedGeometryTarget,
    SelectionTarget,
    SketchReferenceGeometry,
    SketchReferenceTarget,
    StartExtentArg,
    VectorArg,
    WorldDatumTarget,
)
from cadquery2crs.representation.parser_v03 import CausalGrammarV03, PendingPointerV03
from cadquery2crs.representation.profiles.pointer_v02 import EncodingStateV02
from cadquery2crs.representation.profiles.pointer_v03 import PointerEncodingContextV03
from cadquery2crs.runtime import (
    CandidateKey,
    CandidateRegistry,
    ProfileState,
    SketchReferenceState,
)


PROTOCOL = "pointer-v06-cad-worker-v1"
KINDS = (
    RefKind.BODY,
    RefKind.FACE,
    RefKind.EDGE,
    RefKind.PROFILE,
    RefKind.SKETCH_REFERENCE,
    RefKind.RESOLVED_GEOMETRY,
)


@dataclass(frozen=True)
class WorkerFailure(Exception):
    stage: str
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.stage}/{self.code}: {self.detail}"


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if is_dataclass(value):
        return _plain(asdict(value))
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"CAD worker cannot serialize {type(value).__name__}")


def _geometry_record(value: Any) -> dict[str, Any]:
    if isinstance(value, Point3D):
        return {"type": "Point3D", "point": asdict(value)}
    if not is_dataclass(value):
        raise WorkerFailure("lowering", "unsupported_geometry", type(value).__name__)
    return {"type": type(value).__name__, **_plain(asdict(value))}


def _key_dict(key: CandidateKey) -> dict[str, Any]:
    return {"kind": key.kind.value, "owner": key.owner, "local_index": key.local_index}


def _used_selection_ids(features: Mapping[str, Mapping[str, Any]]) -> set[str]:
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            if isinstance(value.get("selection"), str) and isinstance(
                value.get("source"), Mapping
            ):
                found.add(value["selection"])
            for child in value.values():
                walk(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                walk(child)

    walk(features)
    return found


def _resolved_ids(features: Mapping[str, Mapping[str, Any]]) -> frozenset[str]:
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            if (
                isinstance(value.get("selection"), str)
                and isinstance(value.get("source"), Mapping)
                and value["source"].get("type") == "ResolvedGeometry"
            ):
                found.add(value["selection"])
            for child in value.values():
                walk(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                walk(child)

    walk(features)
    return frozenset(found)


def _refresh_banks(state: CausalCadState) -> CausalCadState:
    state._banks = CandidateRegistry(
        state, state.context.bodies, _resolved_ids(state.features)
    )
    return state


class _LiveSnapshotView(_CausalSnapshotView):
    def __init__(self, state: CausalCadState):
        super().__init__(state)
        by_feature = {
            entry["feature"]: index for index, entry in enumerate(state.sequence)
        }
        profile_creation = {}
        reference_creation = {}
        for feature_id, feature in state.features.items():
            if feature["type"] != "Sketch":
                continue
            for profile_id in feature["profiles"]:
                profile_creation[profile_id] = by_feature[feature_id]
            for reference_id in feature["references"]:
                reference_creation[reference_id] = by_feature[feature_id]
        self.profiles = {
            key: ProfileState(key, profile, transform, profile_creation[key])
            for key, (profile, transform) in state.context.profiles.items()
        }
        self.sketch_references = {
            key: SketchReferenceState(
                key,
                next(
                    (
                        fid
                        for fid, feature in state.features.items()
                        if feature["type"] == "Sketch" and key in feature["references"]
                    ),
                    None,
                ),
                record,
                reference_creation[key],
            )
            for key, record in state.context.references.items()
        }
        self.references = {
            key: state.context.selections[key]
            for key in _resolved_ids(state.features)
            if key in state.context.selections
        }


def empty_state() -> CausalCadState:
    return _refresh_banks(CausalCadState(ReconstructionContext(), (), {}, {}, ()))


def state_from_prefix(
    path: str | Path, action_count: int | None = None
) -> CausalCadState:
    """Execute a supplied construction prefix once, without reading later actions."""
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    if source.get("schema_version") != SCHEMA_VERSION:
        raise WorkerFailure("initial_state", "schema", "prefix must be CRS v0.7")
    sequence = source.get("sequence")
    if not isinstance(sequence, list):
        raise WorkerFailure("initial_state", "sequence", "prefix lacks CRS sequence")
    count = len(sequence) if action_count is None else action_count
    if type(count) is not int or not 0 <= count <= len(sequence):
        raise WorkerFailure(
            "initial_state", "action_count", "invalid prefix action count"
        )
    selected = sequence[:count]
    features = {
        entry["feature"]: deepcopy(source["features"][entry["feature"]])
        for entry in selected
    }
    table = source.get("selections", {})
    uses = _used_selection_ids(features)
    selections = {key: deepcopy(table[key]) for key in uses}
    context = ReconstructionContext(selections=selections)
    active: tuple[str, ...] = ()
    graph: dict[str, tuple[str, tuple[str, ...]]] = {}
    committed_sequence = []
    for step, entry in enumerate(selected):
        if entry.get("index") != step or entry.get("type") != features[
            entry["feature"]
        ].get("type"):
            raise WorkerFailure(
                "initial_state", "sequence", f"prefix entry {step} is inconsistent"
            )
        feature = features[entry["feature"]]
        effects = execute_feature(feature, context)
        if feature["type"] == "Sketch":
            if effects.sketch is None or effects.produced_shapes:
                raise WorkerFailure(
                    "initial_state", "sketch", "prefix Sketch did not yield a sketch"
                )
            context.sketches[entry["feature"]] = effects.sketch
            for key, record in effects.sketch.get("references", {}).items():
                context.references[key] = record
            for key, profile in effects.sketch["profiles"].items():
                context.profiles[key] = (profile, effects.sketch["transform"])
        else:
            outputs = feature.get("body_outputs", ())
            if len(outputs) != len(effects.produced_shapes):
                raise WorkerFailure(
                    "initial_state",
                    "body_count",
                    f"prefix feature {entry['feature']} output count differs",
                )
            for declaration, shape in zip(outputs, effects.produced_shapes):
                valid, reason = _body_is_valid(shape)
                if not valid:
                    raise WorkerFailure("initial_state", "invalid_brep", reason)
                body_id = declaration["body"]
                context.bodies[body_id] = shape
                graph[body_id] = (
                    entry["feature"],
                    tuple(ref["body"] for ref in declaration.get("predecessors", ())),
                )
            active = tuple(
                body for body in active if body not in effects.consumed_bodies
            ) + tuple(item["body"] for item in outputs)
        committed_sequence.append(deepcopy(entry))
    return _refresh_banks(
        CausalCadState(context, active, graph, features, tuple(committed_sequence))
    )


class _SelectionIntern:
    def __init__(self, state: CausalCadState):
        self.state = state
        self.records = {}
        self.by_value = {
            selection_key(record): key
            for key, record in state.context.selections.items()
        }
        ordinals = [
            int(key.rsplit("_", 1)[1])
            for key in state.context.selections
            if key.startswith("selection_") and key.rsplit("_", 1)[1].isdigit()
        ]
        self.next_ordinal = max(ordinals, default=0) + 1

    def intern(self, geometry: Any, locator: Any = None) -> str:
        record = {"geometry": _plain(geometry)}
        if locator is not None:
            record["locator"] = _plain(locator)
        fingerprint = selection_key(record)
        prior = self.by_value.get(fingerprint)
        if prior is not None:
            return prior
        selection_id = f"selection_{self.next_ordinal:06d}"
        self.next_ordinal += 1
        self.by_value[fingerprint] = selection_id
        self.records[selection_id] = record
        return selection_id


class _Lowerer:
    def __init__(
        self, state: CausalCadState, selected: Mapping[str, Any] | None = None
    ):
        self.state = state
        self.selected = dict(selected or {})
        self.selections = _SelectionIntern(state)

    def ref(self, arg: RefArg) -> Any:
        target = arg.target
        if isinstance(target, BodyTarget):
            return {"body": target.body_id}
        if isinstance(target, ProfileTarget):
            return target.profile_id
        if isinstance(target, WorldDatumTarget):
            selection_id = self.selections.intern(world_datum_geometry(target.name))
            return {
                "selection": selection_id,
                "source": {"type": "WorldDatum", "name": target.name},
            }
        if isinstance(target, SketchReferenceTarget):
            record = self.state.context.references.get(target.reference_id)
            if record is None:
                raise WorkerFailure(
                    "lowering", "missing_reference", target.reference_id
                )
            selection_id = self.selections.intern(record["geometry"])
            return {
                "selection": selection_id,
                "source": {"type": "SketchReference", "reference": target.reference_id},
            }
        if isinstance(target, ResolvedGeometryTarget):
            selection_id = target.selection_id
            if selection_id not in self.state.context.selections:
                if target.geometry is None:
                    raise WorkerFailure("lowering", "missing_geometry", selection_id)
                selection_id = self.selections.intern(_geometry_record(target.geometry))
            return {"selection": selection_id, "source": {"type": "ResolvedGeometry"}}
        if isinstance(target, SelectionTarget):
            if arg.kind is RefKind.VERTEX:
                raise WorkerFailure(
                    "lowering", "unsupported_vertex_bank", arg.json_path
                )
            if target.selection_id in self.state.context.selections:
                selection_id = target.selection_id
            else:
                candidate = self.selected.get(target.selection_id)
                if candidate is None or candidate.kind is not arg.kind:
                    raise WorkerFailure(
                        "lowering", "missing_candidate", target.selection_id
                    )
                selection_id = self.selections.intern(
                    candidate.geometry, candidate.metadata.get("locator")
                )
            return {
                "selection": selection_id,
                "source": {"type": "Body", "body": target.source.body_id},
            }
        raise WorkerFailure("lowering", "unsupported_reference", type(target).__name__)

    def value(self, arg: Any) -> Any:
        if isinstance(arg, RefArg):
            return self.ref(arg)
        if isinstance(arg, ParameterArg):
            return {"type": "ModelParameter", "value": arg.value, "role": arg.role}
        if isinstance(arg, (BoolArg, EnumArg)):
            return arg.value
        if isinstance(arg, (FrameArg, PlaneArg, VectorArg)):
            return _plain(asdict(arg.value))
        if isinstance(arg, CurveArg):
            return _geometry_record(arg.value)
        if isinstance(arg, StartExtentArg):
            result = {"type": arg.branch.value}
            if isinstance(arg.value, ParameterArg):
                result["offset"] = self.value(arg.value)
            elif isinstance(arg.value, RecordArg):
                result.update(self.value(arg.value))
            return result
        if isinstance(arg, ExtentArg):
            result = {"type": arg.branch.value}
            if isinstance(arg.value, ParameterArg):
                result["angle"] = self.value(arg.value)
            elif isinstance(arg.value, RecordArg):
                result.update(self.value(arg.value))
            return result
        if isinstance(arg, RecordArg):
            fields = {key: self.value(value) for key, value in arg.fields}
            if arg.slot.startswith("path["):
                return {**fields.pop("entity"), **fields}
            return fields
        if isinstance(arg, GeometryArg):
            value = arg.value
            if isinstance(value, ProfileGeometry):
                loops = []
                for loop in value.loops:
                    row = {
                        "id": loop.loop_id,
                        "is_outer": loop.is_outer,
                        "profile_curves": [
                            _geometry_record(curve) for curve in loop.curves
                        ],
                    }
                    if loop.orientation is not None:
                        row["orientation"] = loop.orientation
                    loops.append(row)
                return {"loops": loops, "properties": dict(value.properties)}
            if isinstance(value, SketchReferenceGeometry):
                row = {
                    "geometry": _geometry_record(value.geometry),
                    "roles": list(value.roles),
                }
                if value.source is not None:
                    row["source"] = self.ref(value.source)
                if value.direction is not None:
                    row["direction"] = _plain(asdict(value.direction))
                if value.mode is not None:
                    row["mode"] = value.mode
                return row
            return _geometry_record(value)
        if isinstance(arg, ListArg):
            return [self.value(item) for item in arg.items]
        raise WorkerFailure("lowering", "unsupported_arg", type(arg).__name__)

    @staticmethod
    def set_field(feature: dict[str, Any], slot: str, value: Any) -> None:
        if slot == "edges":
            slot = "input_entities.edges"
        parts = slot.split(".")
        target = feature
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value

    def action(self, action: Action) -> tuple[dict[str, Any], dict[str, Any]]:
        feature: dict[str, Any] = {"type": action.op.value}
        for arg in action.args:
            if action.op is OpCode.SKETCH and arg.slot in {"profiles", "references"}:
                if arg.slot == "profiles":
                    value = {
                        item.value.profile_id: self.value(item) for item in arg.items
                    }
                else:
                    value = {
                        item.value.reference_id: self.value(item) for item in arg.items
                    }
            else:
                value = self.value(arg)
            self.set_field(feature, arg.slot, value)
        return feature, self.selections.records


def lower_action_v03(
    action: Action, state: CausalCadState, selected: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    return _Lowerer(state, selected).action(action)


def execute_action_v03(
    action: Action,
    feature: Mapping[str, Any],
    selections: Mapping[str, Any],
    state: CausalCadState,
) -> CausalCadState:
    """One kernel execution on a detached context, committed only on success."""
    expected, ordinal = state.next_feature_id(feature["type"])
    if action.feature_id != expected:
        raise WorkerFailure(
            "execution", "feature_id", f"expected {expected}, got {action.feature_id}"
        )
    context = ReconstructionContext(
        sketches=deepcopy(state.context.sketches),
        profiles=deepcopy(state.context.profiles),
        bodies={
            key: shape.copy() if hasattr(shape, "copy") else shape
            for key, shape in state.context.bodies.items()
        },
        selections={**deepcopy(state.context.selections), **deepcopy(dict(selections))},
        references=deepcopy(state.context.references),
    )
    effects = execute_feature(dict(feature), context)
    graph = dict(state.body_graph)
    active = tuple(state.active_bodies)
    recorded = {
        "name": f"{REGISTRY[feature['type']].display_name} {ordinal}",
        **deepcopy(dict(feature)),
    }
    if feature["type"] == "Sketch":
        if effects.sketch is None or effects.produced_shapes:
            raise WorkerFailure(
                "execution", "sketch_result", "Sketch must produce only a sketch state"
            )
        context.sketches[action.feature_id] = effects.sketch
        for reference_id, reference in effects.sketch.get("references", {}).items():
            context.references[reference_id] = reference
        for profile_id, profile in effects.sketch["profiles"].items():
            context.profiles[profile_id] = (profile, effects.sketch["transform"])
    else:
        if not effects.produced_shapes:
            raise WorkerFailure("execution", "empty_body_result", feature["type"])
        if len(effects.produced_shapes) != len(effects.predecessors):
            raise WorkerFailure(
                "execution", "body_count", "kernel output and predecessor counts differ"
            )
        for shape in effects.produced_shapes:
            valid, reason = _body_is_valid(shape)
            if not valid:
                raise WorkerFailure("execution", "invalid_brep", reason)
        next_body = 1 + max(
            (int(key.rsplit("_", 1)[1]) for key in context.bodies), default=0
        )
        outputs = []
        for index, (shape, predecessors) in enumerate(
            zip(effects.produced_shapes, effects.predecessors)
        ):
            body_id = f"body_{next_body + index:06d}"
            context.bodies[body_id] = shape
            graph[body_id] = (action.feature_id, tuple(predecessors))
            outputs.append(
                {
                    "body": body_id,
                    "predecessors": [{"body": item} for item in predecessors],
                }
            )
        active = tuple(
            body for body in active if body not in effects.consumed_bodies
        ) + tuple(item["body"] for item in outputs)
        recorded["body_outputs"] = outputs
        recorded["bounding_box"] = active_bbox(
            tuple(item["body"] for item in outputs), context.bodies
        )
    REGISTRY[feature["type"]].validate_structure(
        recorded, f"$.features.{action.feature_id}"
    )
    features = {**deepcopy(state.features), action.feature_id: recorded}
    sequence = (
        *deepcopy(state.sequence),
        {
            "index": state.step_index,
            "type": feature["type"],
            "feature": action.feature_id,
        },
    )
    return _refresh_banks(CausalCadState(context, active, graph, features, sequence))


def _target_for_candidate(candidate: Any) -> Any:
    key = candidate.key
    if key.kind is RefKind.BODY:
        return BodyTarget(key.owner)
    if key.kind is RefKind.PROFILE:
        return ProfileTarget(key.owner)
    if key.kind is RefKind.SKETCH_REFERENCE:
        return SketchReferenceTarget(key.owner, candidate.metadata.get("sketch_id"))
    if key.kind is RefKind.RESOLVED_GEOMETRY:
        geometry = typed_geometry(
            _plain(candidate.geometry),
            feature_id="live",
            json_path="$.selections.live.geometry",
        ).value
        return ResolvedGeometryTarget(key.owner, geometry=geometry)
    if key.kind in {RefKind.FACE, RefKind.EDGE}:
        identifier = f"candidate_{key.kind.value.lower()}_{key.owner}_{key.local_index}"
        return SelectionTarget(identifier, BodySource(key.owner))
    raise WorkerFailure("candidate_bank", "unsupported_kind", key.kind.value)


def _inline_geometry_atoms(value: Any) -> tuple[str, ...]:
    profile = get_profile("pointer/0.3")
    context = PointerEncodingContextV03(profile, EncodingStateV02(), None, 1)
    context._action = Action("sketch_000001", OpCode.SKETCH, ())
    context.emit_geometry(
        GeometryArg("inline", value, json_path="$.selections.inline.geometry")
    )
    return tuple(atom.token for atom in context.atoms)


class CachedCausalGrammarV03(CausalGrammarV03):
    """B+ local acceleration; canonical B3 still validates every transition.

    Reuse parsed current/proposed prefixes until the next accepted atom or bind.
    Narrow the candidate probes only inside the authored Sketch local-Line
    production. Other paths retain the full 121-label reference oracle.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._statuses = {}
        self._status_bindings = self.bindings
        self.status_parse_count = 0
        self.candidate_probe_count = 0
        self.fast_legal_calls = 0

    def _status(self, tokens):
        if self.bindings is not self._status_bindings:
            self._statuses.clear()
            self._status_bindings = self.bindings
        key = tuple(tokens)
        if key not in self._statuses:
            self.status_parse_count += 1
            self._statuses[key] = super()._status(key)
        return self._statuses[key]

    def advance(self, token):
        status = super().advance(token)
        self._statuses = {tuple(self.tokens): status}
        return status

    def _line_candidates(self):
        tokens = self.tokens
        if (
            not tokens
            or tokens[0] != "<ss>"
            or "<sref>" in tokens
            or "<sx>" not in tokens
        ):
            return None
        # <sx> is local Sketch geometry; declaration/world geometry has no
        # such marker. A validated current prefix rules out malformed suffixes.
        index = len(tokens) - 1 - tokens[::-1].index("<sx>")
        tail = tokens[index:]
        if tail == ["<sx>"]:
            return (
                "<arc>",
                "<circle>",
                "<earc>",
                "<ellipse>",
                "<line>",
                "<nurbs>",
                "<polyline>",
            )
        if len(tail) < 2 or tail[1] != "<line>" or len(tail) > 10:
            return None
        if any(tail[i] != "<lv>" for i in range(2, len(tail), 2)):
            return None
        if len(tail) in (2, 4, 6, 8):
            return ("<lv>",)
        if len(tail) == 10:
            return ("<es>", "<result_bodies>", "<sl>", "<sp>", "<sref>", "<sx>")
        return None

    def legal_next(self):
        status = self._status(tuple(self.tokens))
        if (
            status.pending_pointer is not None
            or status.program_complete
            or (
                status.pending_decision is not None
                and status.pending_decision.category in {"numeric", "text"}
            )
        ):
            return ()
        candidates = self._line_candidates()
        if candidates is None:
            candidates = GRAMMAR_INVENTORY
        else:
            self.fast_legal_calls += 1
            # Preserve reference ordering, including argmax tie-breaking.
            candidates = tuple(atom for atom in GRAMMAR_INVENTORY if atom in candidates)
        labels = []
        for atom in candidates:
            self.candidate_probe_count += 1
            try:
                self._status((*self.tokens, atom))
            except PointerParseError:
                continue
            labels.append(atom)
        return tuple(labels)


def _grammar_decision(grammar: CausalGrammarV03) -> dict[str, Any] | None:
    decision = grammar.next_decision()
    if decision is None:
        return None
    if isinstance(decision, PendingPointerV03):
        return {
            "category": "pointer",
            "position": decision.position,
            "kind": decision.kind.value,
            "role": decision.role,
        }
    return {
        "category": decision.category,
        "choices": list(decision.choices),
        "numeric_kind": decision.numeric_kind.value if decision.numeric_kind else None,
        **(
            {"numeric_role": decision.numeric_role}
            if hasattr(decision, "numeric_role")
            else {}
        ),
        **(
            {"structured_context": decision.structured_context}
            if hasattr(decision, "structured_context")
            else {}
        ),
    }


class CadSession:
    def __init__(self, grammar_runtime="reference"):
        self.sketch_v2 = grammar_runtime in ("sketch-v2", "sketch-v22")
        self.grammar_class = (
            CachedCausalGrammarV03 if grammar_runtime == "cached" else CausalGrammarV03
        )
        if grammar_runtime in ("sketch-v2", "sketch-v22"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from scripts.sketch_v2_grammar import CausalSketchGrammarV2

            self.grammar_class = CausalSketchGrammarV2
            if grammar_runtime == "sketch-v22":
                from scripts.sketch_v22_grammar import CausalSketchGrammarV22
                from scripts.sketch_v22_occ import install_exact_knot_constructor

                self.grammar_class = CausalSketchGrammarV22
                install_exact_knot_constructor()
                from scripts.sketch_v22_geometry import install_geometry_reader

                install_geometry_reader()
        self.temporary = tempfile.TemporaryDirectory(prefix="pointer-v06-live-")
        self.state = empty_state()
        self.execution_id = "live-pointer-v06"
        self.grammar: CausalGrammarV03 | None = None
        self.banks: dict[RefKind, CausalBankV02] = {}
        self.selected: dict[str, Any] = {}
        self.result_bodies: tuple[str, ...] | None = None
        self.finished = False

    def close(self) -> None:
        self.temporary.cleanup()

    def summary(self) -> dict[str, Any]:
        return {
            "action_index": self.state.step_index,
            "active_bodies": list(self.state.active_bodies),
            "historical_bodies": list(self.state.historical_bodies),
            "body_count": len(self.state.context.bodies),
            "profile_count": len(self.state.context.profiles),
            "sketch_reference_count": len(self.state.context.references),
            "candidate_counts": {
                kind.value: len(
                    self.state.candidates(
                        kind,
                        include_historical=kind
                        in {RefKind.BODY, RefKind.FACE, RefKind.EDGE},
                    )
                )
                for kind in KINDS
            },
        }

    def snapshot(self) -> str:
        destination = Path(self.temporary.name) / f"step-{self.state.step_index:06d}"
        if not destination.exists():
            write_native_snapshot(_LiveSnapshotView(self.state), destination)
        return str(destination)

    def initialize(
        self, prefix_crs: str | None = None, prefix_actions: int | None = None
    ) -> dict[str, Any]:
        self.state = (
            state_from_prefix(prefix_crs, prefix_actions)
            if prefix_crs
            else empty_state()
        )
        self.grammar = None
        self.result_bodies = None
        self.finished = False
        return {"summary": self.summary(), "snapshot": self.snapshot()}

    def begin_action(self) -> dict[str, Any]:
        if self.finished:
            raise WorkerFailure(
                "grammar",
                "program_complete",
                "a final program has already been emitted",
            )
        if self.grammar is not None:
            raise WorkerFailure(
                "grammar", "action_open", "complete or fail the current action first"
            )
        step = self.state.step_index
        by_feature = {
            entry["feature"]: index for index, entry in enumerate(self.state.sequence)
        }
        profile_created = {}
        reference_created = {}
        for feature_id, feature in self.state.features.items():
            if feature["type"] == "Sketch":
                profile_created.update(
                    {key: by_feature[feature_id] for key in feature["profiles"]}
                )
                reference_created.update(
                    {key: by_feature[feature_id] for key in feature["references"]}
                )
        self.banks = {}
        for kind in KINDS:
            rows = self.state.candidates(
                kind,
                include_historical=kind in {RefKind.BODY, RefKind.FACE, RefKind.EDGE},
            )
            candidates = []
            for candidate in rows:
                if kind in {RefKind.BODY, RefKind.FACE, RefKind.EDGE}:
                    created = by_feature[self.state.body_graph[candidate.key.owner][0]]
                elif kind is RefKind.PROFILE:
                    created = profile_created[candidate.key.owner]
                elif kind is RefKind.SKETCH_REFERENCE:
                    created = reference_created[candidate.key.owner]
                else:
                    created = max(0, step - 1)
                candidates.append(
                    BoundCandidateV02(
                        candidate.key, _target_for_candidate(candidate), created
                    )
                )
            self.banks[kind] = CausalBankV02(
                self.execution_id, step, kind, tuple(candidates)
            )
        bindings = CausalBindingsV02(self.execution_id, tuple(self.banks.values()))
        feature_counts = {
            operation: sum(
                feature["type"] == operation for feature in self.state.features.values()
            )
            for operation in REGISTRY
        }
        self.grammar = self.grammar_class(
            bindings,
            action_offset=step,
            profile_count=len(self.state.context.profiles),
            reference_count=len(self.state.context.references),
            feature_counts=feature_counts,
        )
        self.selected = {}
        return {
            "summary": self.summary(),
            "snapshot": self.snapshot(),
            "decision": _grammar_decision(self.grammar),
        }

    def advance(self, atom: str) -> dict[str, Any]:
        if self.grammar is None:
            raise WorkerFailure("grammar", "no_action", "begin an action first")
        self.grammar.advance(atom)
        decision = _grammar_decision(self.grammar)
        runtime = None
        if isinstance(self.grammar, CachedCausalGrammarV03):
            runtime = {
                "status_parse_count": self.grammar.status_parse_count,
                "candidate_probe_count": self.grammar.candidate_probe_count,
                "fast_legal_calls": self.grammar.fast_legal_calls,
            }
        return {
            "decision": decision,
            "atoms": len(self.grammar.tokens),
            "closed": atom == "<es>",
            "complete": atom == "<em>",
            "grammar_runtime": runtime,
        }

    def bind(self, kind: str, index: int, key: Mapping[str, Any]) -> dict[str, Any]:
        if self.grammar is None:
            raise WorkerFailure("grammar", "no_action", "begin an action first")
        pending = self.grammar.next_decision()
        if not isinstance(pending, PendingPointerV03) or pending.kind.value != kind:
            raise WorkerFailure(
                "pointer", "pending_kind", "generated marker and requested bank differ"
            )
        bank = self.banks[pending.kind]
        if type(index) is not int or not 0 <= index < len(bank.candidates):
            raise WorkerFailure(
                "pointer", "bank_index", f"{kind} bank index {index} is unavailable"
            )
        candidate = bank.candidates[index]
        if _key_dict(candidate.key) != dict(key):
            raise WorkerFailure(
                "pointer",
                "external_key",
                "selected CandidateKey disagrees with live bank row",
            )
        binding = PointerBindingV02(
            self.execution_id,
            self.state.step_index,
            self.state.step_index,
            pending.position,
            pending.kind,
            candidate.key,
            index,
        )
        self.grammar.bind(binding)
        if isinstance(candidate.target, SelectionTarget):
            actual = self.state._banks.get(candidate.key)
            if actual is None:
                raise WorkerFailure("pointer", "candidate_missing", repr(candidate.key))
            self.selected[candidate.target.selection_id] = actual
        forced = ()
        forced_numeric_slots = []
        # B3 selection-use productions bind a candidate without repeating its
        # geometry; ordinary resolved references still carry the inline record.
        selection_use = (
            pending.role == "reference_plane"
            or re.fullmatch(r"references\[\d+\]\.source", pending.role) is not None
        )
        if pending.kind is RefKind.RESOLVED_GEOMETRY and not selection_use:
            forced = _inline_geometry_atoms(candidate.target.geometry)
            for position, atom in enumerate(forced):
                if self.sketch_v2:
                    decision = _grammar_decision(self.grammar)
                    if decision and decision["category"] == "numeric":
                        forced_numeric_slots.append(
                            {
                                "position": position,
                                "structured_context": decision.get(
                                    "structured_context"
                                ),
                                "numeric_role": decision.get("numeric_role")
                                or {
                                    "LENGTH": "length",
                                    "ANGLE": "angle",
                                    "INTEGER": "integer",
                                }.get(decision["numeric_kind"], "scalar"),
                            }
                        )
                self.grammar.advance(atom)
        return {
            "decision": _grammar_decision(self.grammar),
            "forced_atoms": list(forced),
            "forced_numeric_slots": forced_numeric_slots,
            "external_key": _key_dict(candidate.key),
        }

    def commit(self, *, final: bool = False) -> dict[str, Any]:
        if self.grammar is None or not self.grammar.tokens:
            raise WorkerFailure(
                "execution", "no_action", "no generated action to commit"
            )
        tokens = self.grammar.tokens
        if final and (
            tokens[-2:] != ["<es>", "<em>"] or self.grammar.next_decision() is not None
        ):
            raise WorkerFailure(
                "execution", "program_end", "final action must close with <es><em>"
            )
        if not final and tokens[-1] != "<es>":
            raise WorkerFailure(
                "execution", "action_end", "intermediate action must close with <es>"
            )
        status = self.grammar._status(tuple(tokens))
        if len(status.complete_actions) != 1:
            raise WorkerFailure(
                "execution",
                "action_count",
                "generated suffix must contain exactly one action",
            )
        if final != (status.result_bodies is not None):
            raise WorkerFailure(
                "execution",
                "result_roots",
                "final root trailer and program end disagree",
            )
        action = status.complete_actions[0]
        feature, selections = lower_action_v03(action, self.state, self.selected)
        committed = execute_action_v03(action, feature, selections, self.state)
        if final:
            roots = status.result_bodies or ()
            if any(root not in committed.context.bodies for root in roots):
                raise WorkerFailure(
                    "execution",
                    "invalid_result_root",
                    "predicted root is absent after CAD execution",
                )
            # Validate the generated complete CRS before the final state is
            # published. A rejected final action leaves the prior live state.
            document_v07_from_dict(
                {
                    "schema_version": SCHEMA_VERSION,
                    "features": committed.features,
                    "sequence": list(committed.sequence),
                    "result_bodies": [{"body": body} for body in roots],
                    "selections": committed.context.selections,
                }
            )
            self.result_bodies = roots
            self.finished = True
        self.state = committed
        self.grammar = None
        return {
            "feature_id": action.feature_id,
            "feature": committed.features[action.feature_id],
            "summary": self.summary(),
            "snapshot": self.snapshot(),
            "result_bodies": list(self.result_bodies) if self.result_bodies else None,
        }

    def export(self, output_dir: str, *, partial: bool = False) -> dict[str, Any]:
        if not partial and not self.finished:
            raise WorkerFailure(
                "export", "not_finished", "a complete <em> program is required"
            )
        roots = tuple(self.state.active_bodies if partial else self.result_bodies or ())
        destination = Path(output_dir).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "features": self.state.features,
            "sequence": list(self.state.sequence),
            "result_bodies": [{"body": body} for body in roots],
            "selections": self.state.context.selections,
        }
        if not partial:
            document_v07_from_dict(payload)
        crs_path = destination / (
            "partial-crs.json" if partial else "generated-crs.json"
        )
        crs_path.write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        step_path = None
        if roots:
            import cadquery as cq

            shapes = [self.state.context.bodies[body] for body in roots]
            shape = shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
            step_path = destination / ("partial.step" if partial else "generated.step")
            cq.exporters.export(shape, str(step_path), exportType="STEP")
        return {
            "crs": str(crs_path),
            "step": str(step_path) if step_path else None,
            "result_bodies": list(roots),
            "summary": self.summary(),
        }


def serve(grammar_runtime="reference") -> None:
    session = CadSession(grammar_runtime)
    try:
        labels = list(GRAMMAR_INVENTORY)
        digest = hashlib.sha256(
            json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        print(
            json.dumps(
                {
                    "ok": True,
                    "protocol": PROTOCOL,
                    "representation": "pointer/0.3",
                    "grammar_labels": labels,
                    "grammar_sha256": digest,
                    "sketch_version": (
                        "sketch-v2.2"
                        if grammar_runtime == "sketch-v22"
                        else "sketch-v2.1"
                    )
                    if grammar_runtime in ("sketch-v2", "sketch-v22")
                    else None,
                }
            ),
            flush=True,
        )
        for line in sys.stdin:
            started = time.perf_counter()
            try:
                request = json.loads(line)
                operation = request["op"]
                if operation == "init":
                    result = session.initialize(
                        request.get("prefix_crs"), request.get("prefix_actions")
                    )
                elif operation == "begin_action":
                    result = session.begin_action()
                elif operation == "advance":
                    result = session.advance(request["atom"])
                elif operation == "bind":
                    result = session.bind(
                        request["kind"], request["index"], request["key"]
                    )
                elif operation == "commit":
                    result = session.commit(final=bool(request.get("final", False)))
                elif operation == "export":
                    result = session.export(
                        request["output_dir"],
                        partial=bool(request.get("partial", False)),
                    )
                elif operation == "summary":
                    result = {"summary": session.summary()}
                elif operation == "close":
                    print(json.dumps({"ok": True, "result": {}}), flush=True)
                    break
                else:
                    raise WorkerFailure("protocol", "operation", str(operation))
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "result": result,
                            "worker_internal_seconds": time.perf_counter() - started,
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )
            except Exception as exc:
                if isinstance(exc, WorkerFailure):
                    stage, code = exc.stage, exc.code
                elif isinstance(exc, SelectionResolutionError):
                    stage, code = (
                        "selection_resolution",
                        getattr(exc, "kind", "selection_resolution"),
                    )
                elif isinstance(exc, UnsupportedFeatureVariant):
                    stage, code = "execution", "unsupported_feature_variant"
                elif isinstance(exc, CRSValidationError):
                    stage, code = "semantic_validation", exc.code
                elif isinstance(exc, PointerParseError):
                    stage, code = "grammar", exc.stage
                else:
                    stage, code = "cad_worker", type(exc).__name__
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "stage": stage,
                                "code": code,
                                "message": str(exc),
                            },
                            "summary": session.summary(),
                            "worker_internal_seconds": time.perf_counter() - started,
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3-source", type=Path, required=True)
    parser.add_argument(
        "--grammar-runtime",
        choices=("reference", "cached", "sketch-v2", "sketch-v22"),
        default="reference",
    )
    args = parser.parse_args()
    expected = (
        args.b3_source / "src" / "cadquery2crs" / "representation" / "parser_v03.py"
    ).is_file()
    if not expected or Path(_b3_source or "").resolve() != args.b3_source.resolve():
        raise SystemExit(
            "POINTER_V06_B3_SOURCE and --b3-source must identify canonical B3 source"
        )
    serve(args.grammar_runtime)


if __name__ == "__main__":
    main()
