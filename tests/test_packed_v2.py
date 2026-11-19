import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from models.crs_pointercad.brep_bridge import PackedV2Record


def test_pack_hash_gate_and_cache_bound(tmp_path):
    pack = tmp_path / "record.pack"
    state = {
        "step_index": 0,
        "active_bodies": [],
        "historical_bodies": [],
        "body_nodes": [],
        "profiles": {},
        "sketch_references": {},
        "references": {},
        "candidates": {
            kind: []
            for kind in (
                "BODY",
                "EDGE",
                "FACE",
                "PROFILE",
                "RESOLVED_GEOMETRY",
                "SKETCH_REFERENCE",
            )
        },
    }
    with ZipFile(pack, "w", compression=ZIP_STORED) as archive:
        archive.writestr("step-000000/state.json", json.dumps(state))
        archive.writestr(
            "step-000000/view.json",
            json.dumps({"format": "stage2a3-native-view-v2", "owners": []}),
        )
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="changed"):
        PackedV2Record(pack, "0" * 64)
    record = PackedV2Record(pack, digest, cache_bytes=128)
    state, brep = record.state_for(0)
    assert brep.face_features.shape == (0, 32, 32, 8)
    assert record.owner_bytes == 0
    stat = record.stat_identity
    record.close()
    reused = PackedV2Record(pack, digest, cache_bytes=128, verified_stat=stat)
    assert reused.hash_bytes == 0
    reused.close()
    with ZipFile(pack, "a", compression=ZIP_STORED) as archive:
        archive.writestr("extra", "changed")
    with pytest.raises(ValueError, match="stale"):
        PackedV2Record(pack, digest, verified_stat=stat)


def test_json_member_bound_precedes_decode(tmp_path):
    pack = tmp_path / "record.pack"
    with ZipFile(pack, "w", compression=ZIP_STORED) as archive:
        archive.writestr("step-000000/state.json", "x" * 200)
    record = PackedV2Record(
        pack, hashlib.sha256(pack.read_bytes()).hexdigest(), max_member_bytes=100
    )
    with pytest.raises(MemoryError, match="JSON exceeds"):
        record.state_for(0)
    record.close()


def test_native_state_budget_env_is_bounded(tmp_path, monkeypatch):
    pack = tmp_path / "record.pack"
    with ZipFile(pack, "w"):
        pass
    monkeypatch.setenv("B4_NATIVE_MAX_STATE_BYTES", str(320 << 20))
    record = PackedV2Record(pack, hashlib.sha256(pack.read_bytes()).hexdigest())
    assert record.max_state_bytes == 320 << 20
    record.close()
    monkeypatch.setenv("B4_NATIVE_MAX_STATE_BYTES", str(513 << 20))
    with pytest.raises(ValueError, match="between 256 and 512 MiB"):
        PackedV2Record(pack, "unused")
