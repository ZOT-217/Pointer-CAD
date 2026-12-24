"""Native input reuse must preserve gradients, BN buffers and record identity."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pcad_extended.networks.geometry_encoder import GeometryEncoder
from pcad_extended.networks.model import PCADModel
from pcad_extended.candidates.native_inputs import NativeInputCache


def record(root, seed=0):
    root.mkdir()
    rng = np.random.default_rng(seed)

    def keys(kind, n):
        return [dict(kind=kind, owner="body_000001", local_index=i) for i in range(n)]

    meta = dict(face_adjacency=[[0, 1]], keys=[keys("FACE", 2), keys("EDGE", 1), []])
    (root / "body.json").write_text(json.dumps(meta))
    np.savez(
        root / "body.npz",
        face_features=rng.normal(size=(2, 8, 8, 8)).astype("float32"),
        edge_features=rng.normal(size=(1, 8, 12)).astype("float32"),
        loose_edge_features=np.empty((0, 8, 12), dtype="float32"),
    )
    curve = rng.normal(size=(8, 12)).astype("float32")
    np.savez(
        root / "declared-000002.npz", profile_curve=curve, reference_curve=curve + 1
    )
    snapshot = dict(
        step_index=2,
        owners=[dict(owner="body_000001", block="body")],
        candidate_banks={k: keys(k, n) for k, n in [("FACE", 2), ("EDGE", 1)]},
        profiles={
            "profile_000001": dict(
                loops=[dict(outer=True, curves=["profile_curve"])], frame=[0.0] * 12
            )
        },
        references={
            "reference_000001": dict(curve="reference_curve", roles=["construction"]),
            "reference_000002": dict(
                parameters=[1.0, 2.0, 3.0], type="Point3D", roles=["feature_input"]
            ),
        },
    )
    return snapshot


def test_only_in_memory_face_curvature_is_limited(tmp_path):
    root = tmp_path / "record"
    snapshot = record(root)
    path = root / "body.npz"
    with np.load(path) as archive:
        arrays = dict(archive)
    faces = arrays["face_features"]
    faces[0, 0, :3, 6] = [-1e17, 42, 1e17]
    np.savez(path, **arrays)
    owner = NativeInputCache().prepare(root, snapshot).owners[0]
    expected = faces.copy()
    expected[..., 6] = np.clip(expected[..., 6], -1e8, 1e8)
    np.testing.assert_array_equal(owner.faces.numpy(), expected)
    np.testing.assert_array_equal(owner.edges.numpy(), arrays["edge_features"])
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["face_features"], faces)


def test_record_switch_lru_and_oversized_inputs_keep_inflight_values(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    sa = record(a)
    sb = record(b, 7)
    cache = NativeInputCache()
    first = cache.prepare(a, sa)
    with patch(
        "pcad_extended.candidates.native_inputs.np.load",
        side_effect=AssertionError("cached input reopened"),
    ):
        again = cache.prepare(a, sa)
    assert again.owners[0] is first.owners[0]
    assert again.declared_curves is first.declared_curves
    before = first.owners[0].faces.clone()
    other = cache.prepare(b, sb)
    assert not torch.equal(other.owners[0].faces, before)
    torch.testing.assert_close(first.owners[0].faces, before, rtol=0, atol=0)
    assert all(
        t.device.type == "cpu" and not t.requires_grad
        for t in (other.owners[0].faces, other.declared_curves)
    )
    # An owner larger than the retention budget still loads for the action.
    small = NativeInputCache(max_bytes=1)
    out = small.prepare(a, sa)
    assert not small.entries and small.retained_bytes == 0
    torch.testing.assert_close(out.owners[0].faces, first.owners[0].faces)
    # A future declared state is not eagerly opened.
    future = dict(sa, step_index=3)
    np.savez(a / "declared-000003.npz", future_curve=np.ones((8, 12), dtype="float32"))
    owner_bytes = sum(
        t.numel() * t.element_size()
        for t in (first.owners[0].faces, first.owners[0].edges, first.owners[0].loose)
    )
    lru = NativeInputCache(max_bytes=owner_bytes + 1000)
    lru.prepare(a, sa)
    lru.prepare(a, future)
    assert lru.retained_bytes <= lru.max_bytes
    assert ("declared", 3) in lru.entries
    assert ("declared", 2) not in lru.entries


def test_checkpoint_backward_does_no_io_and_matches_bn_gradients_and_resume(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    a, b = tmp_path / "a", tmp_path / "b"
    sa = record(a)
    sb = record(b, 3)
    geometry = GeometryEncoder().train()
    reference = deepcopy(geometry)
    reference.input_cache = NativeInputCache(max_bytes=0)
    keys_before = set(geometry.state_dict())
    carrier = SimpleNamespace(
        geometry=geometry,
        value_head=geometry.face_projection,
        training=True,
        native_bf16_autocast=False,
        native_activation_checkpoint=True,
    )
    optimizer = torch.optim.AdamW(geometry.parameters(), lr=1e-4)
    ref_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4)
    # Different records within one batch: switching the cache must not alter
    # inputs captured by the first action's later checkpoint recomputation.
    for _ in range(2):
        optimizer.zero_grad()
        ref_optimizer.zero_grad()
        expected = [reference(root, snap) for root, snap in ((a, sa), (b, sb))]
        actual = [
            PCADModel.encode_geometry(carrier, root, snap)
            for root, snap in ((a, sa), (b, sb))
        ]
        for left, right in zip(actual, expected):
            assert list(left) == list(right)
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

        def loss(outputs):
            return sum(v.square().mean() for row in outputs for v in row.values())

        loss(expected).backward()
        with (
            patch(
                "pcad_extended.candidates.native_inputs.np.load",
                side_effect=AssertionError("backward NPZ read"),
            ),
            patch.object(
                Path, "read_text", side_effect=AssertionError("backward JSON read")
            ),
        ):
            loss(actual).backward()
        for name, p in geometry.named_parameters():
            ref = dict(reference.named_parameters())[name]
            if ref.grad is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
        for name, buffer in geometry.named_buffers():
            torch.testing.assert_close(
                buffer, dict(reference.named_buffers())[name], rtol=0, atol=0
            )
        optimizer.step()
        ref_optimizer.step()
    assert set(geometry.state_dict()) == keys_before
    # The cache is not saved state. Cold-cache reload retains all parameters/BN.
    restored = GeometryEncoder().train()
    restored.load_state_dict(geometry.state_dict(), strict=True)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    assert not restored.input_cache.entries
    optimizer.zero_grad()
    restored_optimizer.zero_grad()
    left = geometry(b, sb)
    right = restored(b, sb)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    loss([left]).backward()
    loss([right]).backward()
    optimizer.step()
    restored_optimizer.step()
    for name, value in geometry.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)


@torch.no_grad()
def test_geometry_eval_matches_training_despite_unrelated_rank_buffers(tmp_path):
    torch.manual_seed(31)
    root = tmp_path / "part"
    snapshot = record(root)
    geometry = GeometryEncoder().train()
    expected = geometry(root, snapshot)
    # Mimic a checkpoint saved after other parts on another rank.
    for name, value in geometry.named_buffers():
        if name.endswith("running_mean"):
            value.fill_(17)
        elif name.endswith("running_var"):
            value.fill_(0.03)
    saved = {k: v.clone() for k, v in geometry.named_buffers()}
    geometry.eval()
    actual = geometry(root, snapshot)
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], atol=1e-5, rtol=1e-5)
    for name, value in geometry.named_buffers():
        assert torch.equal(value, saved[name])


@torch.no_grad()
def test_geometry_eval_single_face_no_adjacency_and_single_curve(tmp_path):
    root = tmp_path / "single"
    snapshot = record(root)
    metadata = json.loads((root / "body.json").read_text())
    face = metadata["keys"][0][:1]
    metadata.update(face_adjacency=[], keys=[face, [], []])
    (root / "body.json").write_text(json.dumps(metadata))
    snapshot.update(candidate_banks={"FACE": face}, profiles={}, references={})
    np.savez(
        root / "body.npz",
        face_features=np.ones((1, 8, 8, 8), dtype="float32"),
        edge_features=np.empty((0, 8, 12), dtype="float32"),
        loose_edge_features=np.empty((0, 8, 12), dtype="float32"),
    )
    geometry = GeometryEncoder().eval()
    outputs = geometry(root, snapshot)
    assert {k[0] for k in outputs} == {"FACE", "BODY"}
    assert all(torch.isfinite(v).all() for v in outputs.values())
    curve = geometry._curve(torch.ones(1, 8, 12))
    assert curve.shape == (1, 128) and torch.isfinite(curve).all()


def test_single_curve_keeps_geometry_and_input_gradient():
    torch.manual_seed(93)
    geometry = GeometryEncoder().train()
    curve = torch.randn(1, 32, 12, requires_grad=True)
    output = geometry._curve(curve)
    output.square().mean().backward()
    assert torch.isfinite(curve.grad).all() and curve.grad.norm() > 1e-6
    geometry.eval()
    with torch.no_grad():
        torch.testing.assert_close(geometry._curve(curve), output)
        shifted = curve.clone()
        shifted[:, :, 0] += 0.25
        assert not torch.allclose(output, geometry._curve(shifted), atol=1e-4)


def test_single_physical_graph_edge_is_not_two_independent_samples(tmp_path):
    from dataclasses import replace

    torch.manual_seed(97)
    root = tmp_path / "pair"
    snapshot = record(root)
    geometry = GeometryEncoder().eval()
    raw = geometry.prepare(root, snapshot)
    owner = raw.owners[0]
    shifted = owner.edges.clone()
    shifted[:, :, 0] += 0.5
    new = replace(raw, owners=(replace(owner, edges=shifted),))
    key = ("EDGE", "body_000001", 0)
    before = geometry(root, snapshot, prepared=raw)[key]
    after = geometry(root, snapshot, prepared=new)[key]
    assert (after - before).abs().max() > 1e-4
