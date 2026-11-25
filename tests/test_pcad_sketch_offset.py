"""FACE placement preserves signed offsets without changing the reference."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from pcad_extended.representation.geometry_codec import (
    decode_cs,
    encode_cs,
    frame,
    point,
    xyz,
)


@pytest.mark.parametrize(
    "normal",
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 2, 3]],
)
def test_coplanar_and_signed_offset_roundtrips(normal):
    n = np.array(normal, dtype=float)
    n /= np.linalg.norm(n)
    x = np.eye(3)[np.argmin(np.abs(n))]
    transform = frame([0.1, -0.2, 0.3], n, x)
    plane = dict(origin=transform["origin"], normal=point(n))
    # An in-plane translation must not be confused with a normal offset.
    transform["origin"] = point(
        xyz(transform["origin"]) + 0.2 * xyz(transform["x_axis"])
    )
    encoded = encode_cs(plane, transform, 0.5)
    decoded = decode_cs(plane, **encoded)
    for field in ("origin", "x_axis", "y_axis", "z_axis"):
        np.testing.assert_allclose(
            xyz(decoded[field]), xyz(transform[field]), atol=1e-12, rtol=0
        )
    for offset in (-0.001, 0.001):
        shifted = deepcopy(transform)
        shifted["origin"] = point(xyz(transform["origin"]) + n * offset)
        encoded = encode_cs(plane, shifted, 0.5)
        assert encoded["offset"] == pytest.approx(offset)
        decoded = decode_cs(plane, **encoded)
        for field in ("origin", "x_axis", "y_axis", "z_axis"):
            np.testing.assert_allclose(
                xyz(decoded[field]), xyz(shifted[field]), atol=1e-12, rtol=0
            )


def test_real_audit_sample_preserves_one_mm_offset():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/sketch_offset_audit_060.json").read_text()
    )
    plane, transform = fixture["plane"], fixture["transform"]
    assert fixture["reference_source"] == {"type": "Body", "body": "body_000003"}
    # Reproduce the old legal stream without invoking the now-guarded encoder.
    projected = deepcopy(transform)
    projected["origin"]["z"] = plane["origin"]["z"]
    encoded = encode_cs(plane, projected, fixture["scale"])
    decoded = decode_cs(plane, **encoded)
    error_mm = (
        (xyz(decoded["origin"]) - xyz(transform["origin"]))
        * 1000
        / fixture["global_scale"]
    )
    np.testing.assert_allclose(error_mm, [0, 0, 1], atol=1e-10, rtol=0)
    before = deepcopy(fixture)
    encoded = encode_cs(plane, transform, fixture["scale"])
    assert encoded["offset"] * 1000 / fixture["global_scale"] == pytest.approx(-1)
    decoded = decode_cs(plane, **encoded)
    for field in ("origin", "x_axis", "y_axis", "z_axis"):
        np.testing.assert_allclose(
            xyz(decoded[field]), xyz(transform[field]), atol=1e-12, rtol=0
        )
    assert fixture == before


def sketch_source(reference_type):
    from pcad_extended.representation.encoder import Encoder
    from pcad_extended.representation.geometry_codec import plane_geometry

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/sketch_offset_audit_060.json").read_text()
    )
    transform = (
        fixture["transform"]
        if reference_type == "Body"
        else frame([0.2, -0.3, 0.4], [1, 2, 3], [0, 1, 0])
    )
    plane = plane_geometry(
        dict(
            origin=fixture["plane"]["origin"],
            normal=fixture["plane"]["normal"],
            x_axis=[1, 0, 0],
        )
    )
    feature = dict(
        type="Sketch",
        transform=transform,
        reference_plane=dict(
            selection="s",
            source=fixture["reference_source"]
            if reference_type == "Body"
            else dict(type="ResolvedGeometry"),
        ),
        profiles={},
        references={},
    )
    key = dict(kind="FACE", owner="body_000003", local_index=13)
    encoder = Encoder(
        dict(
            features={"sketch_000004": feature}, selections={"s": dict(geometry=plane)}
        ),
        dict(sketches={"sketch_000004": dict(scale_global=0.5)}),
        dict(
            selections=[
                dict(
                    json_path="$.features.sketch_000004.reference_plane",
                    execution_candidate=key,
                )
            ]
        ),
    )
    return encoder.action("sketch_000004"), feature, plane, key


@pytest.mark.parametrize("reference_type", ["Body", "ResolvedGeometry"])
def test_encoder_grammar_lowerer_preserve_frame_and_reference(reference_type):
    from types import SimpleNamespace
    from unittest.mock import patch
    from pcad_extended.representation import grammar as g
    from pcad_extended.execution.state import State
    from pcad_extended.execution.lowering import Lowerer

    tree, original, plane, key = sketch_source(reference_type)
    if reference_type == "Body":
        assert tree["value"]["plane"] == dict(tag="<pface>", value=key)
        assert tree["value"]["placement"]["offset"] < 0
    else:
        assert tree["value"]["placement"] == {}
        assert tree["value"]["plane"]["value"]["origin"] == list(
            original["transform"]["origin"].values()
        )
    assert not {"origin", "direction", "rotation"} & tree["value"].keys()
    candidate = SimpleNamespace(
        key=SimpleNamespace(kind=SimpleNamespace(value="FACE"), owner=key["owner"]),
        geometry=plane,
        metadata={},
    )
    with (
        patch.object(g, "quantize", lambda x, slot: float(x)),
        patch.object(g, "dequantize", lambda x, slot: float(x)),
    ):
        tokens, selected = [], {}
        g.emit(g.N("Action"), tree, tokens, selected)
        tokens.append("<es>")
        parsed, _ = g.parse(tokens, selected, bind=lambda kind, key, field: candidate)
    lower = Lowerer(State())
    decoded = lower.action(parsed)
    for field in ("origin", "x_axis", "y_axis", "z_axis"):
        np.testing.assert_allclose(
            xyz(decoded["transform"][field]),
            xyz(original["transform"][field]),
            atol=1e-12,
            rtol=0,
        )
    assert decoded["reference_plane"]["source"] == original["reference_plane"]["source"]
    payload, _ = g.encode(tree)
    assert len(payload["pointer_targets"]) == (1 if reference_type == "Body" else 0)
    # Both branches also traverse the actual 1024-bin grammar; no float tokens
    # or ground-truth fields are injected into the quantized decoder.
    parsed, _ = g.parse(
        g.tokens_from_ids(payload["value_ids"]),
        g.pointer_selections(payload["value_ids"], payload["pointer_values"]),
        bind=lambda kind, key, field: candidate,
    )
    quantized = Lowerer(State()).action(parsed)
    np.testing.assert_allclose(
        xyz(quantized["transform"]["origin"]),
        xyz(original["transform"]["origin"]),
        atol=0.006,
        rtol=0,
    )


def test_explicit_plane_rejects_duplicate_frame_and_old_contract():
    from pcad_extended.representation import grammar as g
    from pcad_extended.networks.checkpoint import load_model_state

    tree, _, _, _ = sketch_source("ResolvedGeometry")
    tree["value"]["placement"] = dict(direction="<zp>", origin=[0, 0], rotation=0)
    with pytest.raises(ValueError, match="unrepresented_fields"):
        g.encode(tree)
    with pytest.raises(
        ValueError, match="checkpoint_vocabulary_or_architecture_mismatch"
    ):
        load_model_state(None, dict(contract="strict-typed-frame-20261107"))


def test_face_offset_range_is_explicit_and_never_clamped():
    from pcad_extended.representation.numeric import quantize, dequantize

    assert dequantize(quantize(0, "sketch_cs_offset"), "sketch_cs_offset") == 0
    for offset in (-2, 2):
        assert (
            dequantize(quantize(offset, "sketch_cs_offset"), "sketch_cs_offset")
            == offset
        )
    with pytest.raises(ValueError, match="out_of_range:sketch_cs_offset"):
        quantize(2.1, "sketch_cs_offset")
