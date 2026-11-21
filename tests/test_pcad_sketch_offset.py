"""The current two-coordinate contract must not silently erase plane offsets."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from pcad_extended.geometry import decode_cs, encode_cs, frame, point, xyz


@pytest.mark.parametrize(
    "normal",
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 2, 3]],
)
def test_coplanar_roundtrip_and_both_offset_signs(normal):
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
        with pytest.raises(
            ValueError, match="unsupported_variant:Sketch.normal_offset"
        ):
            encode_cs(plane, shifted, 0.5)


def test_real_audit_sample_reproduces_one_mm_loss_and_is_rejected():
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
    with pytest.raises(ValueError, match="unsupported_variant:Sketch.normal_offset"):
        encode_cs(plane, transform, fixture["scale"])
    assert fixture == before
