"""Numeric contract properties, including all canonical bins and old-data rejection."""

import math
import pytest
from pcad_extended.representation.numeric import (
    ANGLE_TABLES,
    RANGES,
    SIGNED_ANGLE_SLOTS,
    UNSIGNED_ANGLE_SLOTS,
    quantize,
    dequantize,
)


@pytest.mark.parametrize("slot", sorted(ANGLE_TABLES))
def test_codebook_properties(slot):
    table = ANGLE_TABLES[slot]
    assert len(table) == 1023
    assert all(a < b for a, b in zip(table, table[1:]))
    assert (table[0], table[-1]) == RANGES[slot]
    for q, x in enumerate(table):
        assert quantize(x, slot) == q
        assert dequantize(q, slot) == x
    assert dequantize(1023, slot) == 0
    assert quantize(0, slot) != 1023
    lo, hi = RANGES[slot]
    max_step = max(b - a for a, b in zip(table, table[1:]))
    previous = -math.inf
    for i in range(10001):
        x = lo + (hi - lo) * i / 10000
        actual = dequantize(quantize(x, slot), slot)
        assert actual >= previous
        assert abs(actual - x) <= max_step / 2 + 1e-14
        previous = actual


@pytest.mark.parametrize("slot", sorted(SIGNED_ANGLE_SLOTS))
def test_signed_symmetry_and_anchors(slot):
    hi = RANGES[slot][1]
    for i in range(2001):
        x = hi * i / 2000
        assert dequantize(quantize(-x, slot), slot) == -dequantize(
            quantize(x, slot), slot
        )
    angles = [0, 45, 90] if slot == "extrude_taper_angle" else [0, 90, 180, 270, 360]
    for deg in angles:
        for sign in [1, -1]:
            x = sign * math.radians(deg)
            assert dequantize(quantize(x, slot), slot) == x


@pytest.mark.parametrize("slot", sorted(UNSIGNED_ANGLE_SLOTS))
def test_unsigned_anchors_and_complements(slot):
    for deg in [0, 90, 180, 270, 360]:
        x = math.radians(deg)
        assert dequantize(quantize(x, slot), slot) == x
    for i in range(2001):
        x = math.pi * i / 2000
        a = dequantize(quantize(x, slot), slot)
        b = dequantize(quantize(2 * math.pi - x, slot), slot)
        assert a + b == pytest.approx(2 * math.pi, abs=1e-14)


def test_non_angle_bins_unchanged():
    for slot, (a, b) in RANGES.items():
        if slot in ANGLE_TABLES:
            continue
        for q in range(1024):
            old = (
                (q - 512) * b / (512 if q <= 512 else 511)
                if a == -b
                else a + (b - a) * q / 1023
            )
            assert dequantize(q, slot) == old
        for i in range(1001):
            x = a + (b - a) * i / 1000
            old = (
                512 + round((512 if x < 0 else 511) * x / b)
                if a == -b
                else round((x - a) * 1023 / (b - a))
            )
            assert quantize(x, slot) == old


def test_old_checkpoint_rejected_before_loading_model():
    from pcad_extended.networks.checkpoint import load_model_state

    with pytest.raises(
        ValueError, match="checkpoint_vocabulary_or_architecture_mismatch"
    ):
        load_model_state(None, {"contract": "strict-sketch-frame-v2"})


def test_old_membership_rejected(tmp_path):
    import json
    from pcad_extended.training.data import FinalRelease

    (tmp_path / "TRANSFER_REPORT.json").write_text(
        json.dumps({"status": "copy_and_representative_checks_complete"})
    )
    (tmp_path / "membership.json").write_text(
        json.dumps({"contract": "strict-sketch-frame-v2"})
    )
    with pytest.raises(ValueError, match="strict_membership_required"):
        FinalRelease(tmp_path, tmp_path / "indexes" / "training")


@pytest.mark.parametrize("kind", ["symmetric", "two"])
def test_quantized_full_turn_remains_closed(kind):
    from test_pcad_foundation_layers import run, prefix, operation
    from pcad_extended.execution.lowering import parameter
    from pcad_extended.representation.geometry_codec import point

    f = operation("RevolveFeature")
    f.update(
        extent_type="SymmetricFeatureExtentType"
        if kind == "symmetric"
        else "TwoSidesFeatureExtentType",
        extent_one=dict(
            type="AngleExtentDefinition", angle=parameter(math.pi, "RevolveAngle")
        ),
        axis=dict(selection="selection_000002", source=dict(type="ResolvedGeometry")),
    )
    if kind == "two":
        f["extent_two"] = dict(
            type="AngleExtentDefinition", angle=parameter(math.pi, "RevolveAngle")
        )
    selections = {
        "selection_000002": dict(
            geometry=dict(
                type="Line3D", start_point=point((0, 0, 0)), end_point=point((0, 0, 1))
            )
        )
    }
    source, _ = run(f, prefix(True), selections, "direct")
    result, _ = run(f, prefix(True), selections, "quantized")
    a = source.context.bodies[source.active_bodies[0]]
    b = result.context.bodies[result.active_bodies[0]]
    assert b.isValid()
    assert len(b.Faces()) == len(a.Faces()) == 4
    assert b.Volume() / 1e9 == pytest.approx(2 * math.pi, abs=1e-9)
    assert abs(a.cut(b).Volume()) < 1e-6
    assert abs(b.cut(a).Volume()) < 1e-6
