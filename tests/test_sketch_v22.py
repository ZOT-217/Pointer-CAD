import math
import pytest
from scripts.sketch_v22_codec import *


@pytest.mark.parametrize("n", [0, 1, 256, 257, 2051, 2058, 65535])
def test_uint16_exact(n):
    assert decode_count(encode_count(n)) == n


def test_count_invalid_and_degree_contract():
    for n in [-1, 65536, 2.5]:
        with pytest.raises(ValueError):
            encode_count(n)
    with pytest.raises(ValueError):
        decode_count([0, 2], 3)


@pytest.mark.parametrize(
    "xs",
    [
        [0.0, 0.0, 1e-13, 1.0, 1.0],
        [300.0, 300.0, 301.0, 731.76367, 731.76367],
        [-5.0, -5.0, -0.01, 0.0, 2.0],
    ],
)
def test_knot_roundtrip_exact_repeats(xs):
    y = decode_knots(encode_knots(xs))
    assert len(y) == len(xs)
    assert all(a <= b for a, b in zip(y, y[1:]))
    assert [a == b for a, b in zip(y, y[1:])] == [a == b for a, b in zip(xs, xs[1:])]
    assert y == pytest.approx(xs, rel=2e-15, abs=2e-15)


def test_positive_and_extreme_failure():
    for x in [1e-12, 0.04, 1000.0]:
        assert positive_decode(positive_encode(x, 0.1), 0.1) == pytest.approx(
            x, rel=1e-14
        )
    for z in [-1e6, math.inf, math.nan]:
        with pytest.raises(ValueError):
            positive_decode(z, 0.1)
    assert (
        role_for("LENGTH", "curve.center_point.x", "center_point.x") == "signed_length"
    )
    assert role_for("LENGTH", "curve.major_radius", "major_radius") == "positive_length"


def test_curve_combinations_and_periodic_preserved():
    c = dict(
        type="NurbsCurve3D",
        degree=2,
        control_points=[{}, {}, {}],
        knots=[-3.0, -3.0, -3.0, 1.0, 1.0, 1.0],
        weights=[1.0, 2.0, 1.0],
        is_periodic=False,
    )
    restored = parse_curve(serialize_curve(c))
    assert restored["knots"] == pytest.approx(c["knots"], abs=2e-15)
    restored["knots"] = c["knots"]
    assert restored == c
    c["is_periodic"] = True
    restored = parse_curve(serialize_curve(c))
    assert restored["knots"] == pytest.approx(c["knots"], abs=2e-15)
    restored["knots"] = c["knots"]
    assert restored == c  # codec preserves, does not certify OCC periodic construction
    c["weights"] = [1.0]
    with pytest.raises(ValueError):
        serialize_curve(c)


def test_version_rejected():
    with pytest.raises(ValueError):
        parse_curve({"schema": "sketch-v2.1"})


def test_parser_explicit_causal_roles_match_compiler():
    import importlib.util, sys, json
    from pathlib import Path

    root = Path(
        "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
    )
    sys.path.insert(0, str(root / "src"))
    from cadquery2crs.representation import ActionProgram, get_profile
    from cadquery2crs.supervision.bindings_v05 import fixture_bindings_v05
    from cadquery2crs.supervision.compiler_v06 import compile_supervision_v06
    from cadquery2crs.supervision.serialization_v06 import serialize_supervision_v06
    from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
    from scripts.sketch_v22_grammar import CausalSketchGrammarV22, SketchCursorV22
    from scripts.sketch_v22_geometry import parse_geometry_v02, install_geometry_reader
    from models.crs_pointercad.sketch_v22 import compile_sketch_v22
    from cadquery2crs.representation import parser_v02, parser_v03

    previous = parser_v02.parse_geometry_v02, parser_v03.parse_geometry_v02
    install_geometry_reader()
    try:
        spec = importlib.util.spec_from_file_location(
            "v22_cases", root / "tests/pointer_v02_fixtures.py"
        )
        f = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = f
        spec.loader.exec_module(f)
        action = f.sketch_action()
        command = get_profile("pointer/0.3").encode_program(
            ActionProgram((action,)), context=f.STATE, result_bodies=("body_000001",)
        )
        bindings = f.supplied_bindings(action, command.tokens)
        targets = compile_supervision_v06(
            command,
            bindings=fixture_bindings_v05(
                command,
                bindings,
                action_offset=1,
                profile_count=f.STATE.profile_count,
                reference_count=f.STATE.reference_count,
            ),
            result_bodies=("body_000001",),
        )
        new = compile_sketch_v22(json.loads(serialize_supervision_v06(targets)))
        parser = CausalSketchGrammarV22(
            CausalBindingsV02(bindings.execution_id, bindings.banks),
            action_offset=1,
            profile_count=f.STATE.profile_count,
            reference_count=f.STATE.reference_count,
        )
        assert parser._status(new["command"]["tokens"]).program_complete
        for slot in new["numeric_sidecar"]:
            decision = parser._status(
                new["command"]["tokens"][: slot["position"]]
            ).pending_decision
            assert decision.structured_context["role"] == slot["v22"]["role"], (
                slot,
                decision,
            )
        # World circle radius also has an explicit positive field; coordinates stay signed.
        from scripts.sketch_v2_grammar import legacy

        tokens = ["<circle>", "<pt>", "0", "0", "0", "<dir>", "0", "0", "1", "<lv>"]
        with pytest.raises(legacy._DecisionRequired) as exc:
            parse_geometry_v02(SketchCursorV22(tokens))
        assert exc.value.decision.structured_context["role"] == "positive_length"
    finally:
        parser_v02.parse_geometry_v02, parser_v03.parse_geometry_v02 = previous


def test_fillet_radius_parameter_is_positive_without_constraining_signed_lengths():
    import sys

    sys.path.insert(0, "/mnt/afs/L202500475/CAD-MLLM-Pipeline/src")
    from scripts.sketch_v22_grammar import ActionReaderV22, SketchCursorV22, legacy
    from cadquery2crs.representation.ir import ParameterKind

    for role, expected in [
        ("FilletRadius", "positive_length"),
        ("ExtrudeDistance", "signed_length"),
    ]:
        reader = object.__new__(ActionReaderV22)
        reader.c = SketchCursorV22(["<lv>"])
        with pytest.raises(legacy._DecisionRequired) as e:
            reader.parameter(
                "radius" if role == "FilletRadius" else "distance",
                ParameterKind.LENGTH,
                role,
            )
        assert e.value.decision.structured_context["role"] == expected
