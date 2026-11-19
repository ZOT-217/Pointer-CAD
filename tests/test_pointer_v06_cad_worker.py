"""Python 3.11 CAD-worker checks against B3's authored CRS branches."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


B3 = Path(
    os.environ.get(
        "POINTER_V06_B3_SOURCE",
        "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021",
    )
)
sys.path.insert(0, str(B3 / "src"))
from cadquery2crs.crs.contexts import ReconstructionContext
from cadquery2crs.representation import ActionProgram, RefKind, get_profile
from cadquery2crs.representation.codecs import CODECS
from cadquery2crs.representation.codecs.base import CodecContext
from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
from cadquery2crs.representation.parser_v03 import (
    CausalGrammarV03,
    PendingPointerV03,
    PointerTokenStreamV03,
    parse_program_v03,
)
from cadquery2crs.representation.ir import ResolvedGeometryTarget
from cadquery2crs.representation.decoder_v01 import CausalCadState
from scripts import pointer_v06_cad_worker as worker
from scripts.pointer_v06_cad_worker import (
    CachedCausalGrammarV03,
    CadSession,
    KINDS,
    _inline_geometry_atoms,
    _key_dict,
    execute_action_v03,
    lower_action_v03,
)


spec = importlib.util.spec_from_file_location(
    "b3_pointer_fixtures", B3 / "tests/pointer_v02_fixtures.py"
)
fixtures = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fixtures
spec.loader.exec_module(fixtures)


NAMES = (
    "sketch-datum-XZ",
    "sketch-self-frame",
    "sketch-roles-2",
    "extrude-operation-NewBodyFeatureOperation",
    "extrude-start-FromEntityStartDefinition-3",
    "revolve-axis-Body",
    "sweep-operation-NewBodyFeatureOperation",
    "loft-NewBodyFeatureOperation-SmoothLoftInterpolation",
    "mirror-False",
    "shell-body-True-Sharp-False",
    "fillet",
    "chamfer-two",
    "boolean-CutBooleanOperation-False-None",
    "transform-RotateTransform",
    "split-True-True",
)
CASES = tuple(case for case in fixtures.CASES if case.name in NAMES)
CRS = Path(
    os.environ.get(
        "POINTER_V06_ARCHIVED_CRS",
        "/mnt/aoss/cad-e2e-sample-smoke-20261017/dataset/train/"
        "ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__03000__"
        "e86febc6-b98b-9354-b445-084b62c011b5/variants/000-v000/representations/crs.json",
    )
)


def test_worker_fast_grammar_matches_reference_sketch_curve_candidates_and_transitions():
    case = next(case for case in fixtures.CASES if case.name == "sketch-self-frame")
    old = get_profile("pointer/0.2").encode_program(
        ActionProgram((case.action,)), context=fixtures.STATE
    )
    command = get_profile("pointer/0.3").encode_program(
        ActionProgram((case.action,)),
        context=fixtures.STATE,
        result_bodies=("body_000001",),
    )
    bindings = fixtures.supplied_bindings(case.action, old.tokens)
    grammars = [
        cls(
            CausalBindingsV02(bindings.execution_id, bindings.banks),
            action_offset=1,
            profile_count=fixtures.STATE.profile_count,
            reference_count=fixtures.STATE.reference_count,
        )
        for cls in (CausalGrammarV03, CachedCausalGrammarV03)
    ]
    candidate_prefixes = {
        index
        for index, atom in enumerate(command.tokens)
        if atom == "<sx>"
        or (
            atom == "<es>"
            and index > 0
            and command.tokens[index - 1] not in {"<es>", "<em>"}
        )
    }
    checked = set()
    for index, atom in enumerate(command.tokens):
        if (index in candidate_prefixes and index not in checked) or grammars[
            1
        ]._line_candidates() is not None:
            assert grammars[0].legal_next() == grammars[1].legal_next()
            checked.add(index)
        status = [grammar.advance(atom) for grammar in grammars]
        assert status[0] == status[1]
        if atom == "<sx>":
            assert grammars[0].legal_next() == grammars[1].legal_next()
        pending = status[0].pending_pointer
        if pending is not None:
            binding = next(
                row for row in bindings.pointers if row.position == pending.position
            )
            assert grammars[0].bind(binding) == grammars[1].bind(binding)
    assert grammars[0].next_decision() == grammars[1].next_decision() is None
    assert grammars[1].fast_legal_calls >= 5
    assert grammars[1].candidate_probe_count < len(grammars[0].tokens) * 121


def _state():
    context = ReconstructionContext(
        selections=dict(fixtures.SELECTIONS),
        references={
            "reference_000001": {
                "geometry": fixtures.SELECTIONS["selection_reference"]["geometry"]
            }
        },
    )
    return CausalCadState(context, (), {}, {}, ())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_v03_parser_lowers_every_family_to_the_existing_crs_codec(case):
    old = get_profile("pointer/0.2").encode_program(
        ActionProgram((case.action,)), context=fixtures.STATE
    )
    command = get_profile("pointer/0.3").encode_program(
        ActionProgram((case.action,)),
        context=fixtures.STATE,
        result_bodies=("body_000001",),
    )
    bindings = fixtures.supplied_bindings(case.action, old.tokens)
    parsed = parse_program_v03(
        PointerTokenStreamV03(command.tokens),
        bindings=bindings,
        action_offset=1,
        profile_count=fixtures.STATE.profile_count,
        reference_count=fixtures.STATE.reference_count,
    )
    feature, new_selections = lower_action_v03(parsed.actions[0], _state())
    assert feature["type"] == case.action.op.value
    if feature["type"] == "SplitFeature":
        # This codec validates its execution-derived BodyOutput sidecar. The
        # generated feature receives that sidecar only after kernel execution.
        feature = {
            **feature,
            "body_outputs": [
                {
                    "body": output.body_id,
                    "predecessors": [
                        {"body": ref.body_id} for ref in output.predecessors
                    ],
                }
                for output in case.action.body_effect.outputs
            ],
        }
    all_selections = {**fixtures.SELECTIONS, **new_selections}
    codec_context = CodecContext(
        SimpleNamespace(selections=all_selections),
        {},
        {"reference_000001": "sketch_000001"},
    )
    recoded = CODECS[feature["type"]].encode(
        case.action.feature_id, feature, codec_context
    )
    repeated = get_profile("pointer/0.3").encode_program(
        ActionProgram((recoded,)),
        context=fixtures.STATE,
        result_bodies=("body_000001",),
    )
    assert repeated.tokens == command.tokens


def test_selected_resolved_geometry_is_emitted_from_its_exact_candidate():
    value = fixtures.VALUES["Line3D"]
    atoms = _inline_geometry_atoms(value)
    assert atoms[:2] == ("<line>", "<pt>")
    assert any(atom == repr(float(value.start_point.x)) for atom in atoms)


@pytest.mark.parametrize(
    "name,role,inline",
    (
        ("sketch-prefix-plane", "reference_plane", False),
        (
            "sketch-source-ResolvedGeometry-selection_resolved-None",
            "references[0].source",
            False,
        ),
        ("revolve-axis-ResolvedGeometry", "axis", True),
    ),
)
@pytest.mark.parametrize("runtime", ("cached", "sketch-v2"))
def test_bind_resolved_geometry_respects_b3_selection_use(name, role, inline, runtime):
    case = next(case for case in fixtures.CASES if case.name == name)
    old = get_profile("pointer/0.2").encode_program(
        ActionProgram((case.action,)), context=fixtures.STATE
    )
    command = get_profile("pointer/0.3").encode_program(
        ActionProgram((case.action,)),
        context=fixtures.STATE,
        result_bodies=("body_000001",),
    )
    bindings = fixtures.supplied_bindings(case.action, old.tokens)
    session = CadSession(grammar_runtime=runtime)
    try:
        session.execution_id = bindings.execution_id
        session.state = SimpleNamespace(step_index=1)
        session.banks = {bank.kind: bank for bank in bindings.banks}
        session.grammar = session.grammar_class(
            CausalBindingsV02(bindings.execution_id, bindings.banks),
            action_offset=1,
            profile_count=fixtures.STATE.profile_count,
            reference_count=fixtures.STATE.reference_count,
        )
        for atom in command.tokens:
            session.advance(atom)
            pending = session.grammar.next_decision()
            if not isinstance(pending, PendingPointerV03):
                continue
            binding = next(
                row for row in bindings.pointers if row.position == pending.position
            )
            bank = session.banks[pending.kind]
            index = next(
                index
                for index, row in enumerate(bank.candidates)
                if row.key == binding.candidate
            )
            before = len(session.grammar.tokens)
            result = session.bind(
                pending.kind.value, index, _key_dict(binding.candidate)
            )
            if pending.kind is not RefKind.RESOLVED_GEOMETRY:
                continue
            assert pending.role == role
            expected = (
                list(_inline_geometry_atoms(bank.candidates[index].target.geometry))
                if inline
                else []
            )
            assert result["forced_atoms"] == expected
            if runtime == "sketch-v2" and inline:
                slots = result["forced_numeric_slots"]
                assert len(slots) == 6
                assert all(slot["numeric_role"] == "length" for slot in slots)
                assert [slot["position"] for slot in slots] == [2, 3, 4, 6, 7, 8]
            assert session.grammar.tokens == list(
                command.tokens[: before + len(expected)]
            )
            assert (
                command.tokens[before + len(expected)] in result["decision"]["choices"]
            )
            if role == "reference_plane":
                assert result["decision"]["choices"] == ["<frame>"]
            return
        pytest.fail("fixture did not reach its resolved-geometry pointer")
    finally:
        session.close()


def test_actual_vertex_entity_has_no_silent_bank_fallback():
    case = next(case for case in fixtures.CASES if case.name == "sketch-plane-VERTEX")
    with pytest.raises(ValueError, match="no certified VERTEX"):
        get_profile("pointer/0.3").encode_program(
            ActionProgram((case.action,)),
            context=fixtures.STATE,
            result_bodies=("body_000001",),
        )


@pytest.mark.skipif(not CRS.is_file(), reason="small archived CAD fixture unavailable")
def test_live_worker_banks_match_exported_model_snapshot_order():
    session = CadSession()
    try:
        session.initialize(str(CRS), prefix_actions=2)
        opened = session.begin_action()
        metadata = json.loads((Path(opened["snapshot"]) / "state.json").read_text())
        for kind in KINDS:
            worker_keys = [_key_dict(row.key) for row in session.banks[kind].candidates]
            model_keys = [row["key"] for row in metadata["candidates"][kind.value]]
            assert worker_keys == model_keys
            assert len(worker_keys) == opened["summary"]["candidate_counts"][kind.value]
        assert opened["summary"]["candidate_counts"]["BODY"] > 0
        assert opened["summary"]["candidate_counts"]["EDGE"] > 0
    finally:
        session.close()


def test_multi_body_execution_commit_preserves_immutable_history(monkeypatch):
    shape = object()
    state = CausalCadState(
        ReconstructionContext(bodies={"body_000001": shape}),
        ("body_000001",),
        {"body_000001": ("extrude_000001", ())},
        {"extrude_000001": {"type": "ExtrudeFeature"}},
        ({"index": 0, "type": "ExtrudeFeature", "feature": "extrude_000001"},),
    )
    effects = SimpleNamespace(
        produced_shapes=(object(), object()),
        predecessors=(("body_000001",), ("body_000001",)),
        consumed_bodies=frozenset({"body_000001"}),
        sketch=None,
    )
    monkeypatch.setattr(worker, "execute_feature", lambda feature, context: effects)
    monkeypatch.setattr(worker, "_body_is_valid", lambda item: (True, ""))
    monkeypatch.setattr(
        worker, "active_bbox", lambda bodies, shapes: {"mock": list(bodies)}
    )
    action = next(case.action for case in CASES if case.name == "split-True-True")
    feature, selections = lower_action_v03(action, state)
    committed = execute_action_v03(action, feature, selections, state)
    assert committed.active_bodies == ("body_000002", "body_000003")
    assert committed.historical_bodies == ("body_000001",)
    assert [
        item["body"] for item in committed.features["split_000001"]["body_outputs"]
    ] == ["body_000002", "body_000003"]
    assert committed.body_graph["body_000002"] == ("split_000001", ("body_000001",))
    assert state.active_bodies == ("body_000001",)
