import json
import hashlib

import pytest

from scripts.mixed500k_asset_reader import AssetReader


def test_relocated_local_range_with_aoss_mirror(tmp_path, monkeypatch):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"xxPAYLOADyy")
    mapping = tmp_path / "paths.json"
    mapping.write_text(json.dumps({"path_prefixes": {"/mnt/afs/old": str(tmp_path)}}))
    monkeypatch.setenv("CAD_MLLM_PATH_MAP", str(mapping))
    monkeypatch.setenv("CAD_MLLM_AOSS_MIRROR", str(tmp_path / "mirror"))
    with AssetReader(
        {"archive": "/mnt/afs/old/asset.bin", "offset": 2, "size": 7}
    ) as stream:
        assert stream.read() == b"PAYLOAD"


def test_missing_staged_asset_does_not_fall_back_to_aoss(tmp_path, monkeypatch):
    monkeypatch.setenv("CAD_MLLM_AOSS_MIRROR", str(tmp_path / "mirror"))
    monkeypatch.delenv("CAD_MLLM_LOCAL_ASSET_MAP", raising=False)
    with pytest.raises(FileNotFoundError) as error:
        AssetReader({"path": "/mnt/aoss/release/not-staged.bin"})
    assert str(tmp_path / "mirror/release/not-staged.bin") in str(error.value)


def test_checkpoint_signature_uses_relocated_file_without_rewriting_run_identity(
    tmp_path, monkeypatch
):
    from pcad_extended.generation import checkpoint_identity

    checkpoint = tmp_path / "step-1.pt"
    checkpoint.write_bytes(b"fixture")
    mapping = tmp_path / "paths.json"
    mapping.write_text(
        json.dumps({"path_prefixes": {"/mnt/afs/old-run": str(tmp_path)}})
    )
    monkeypatch.setenv("CAD_MLLM_PATH_MAP", str(mapping))
    signature = checkpoint_identity("/mnt/afs/old-run/step-1.pt")
    assert signature == {
        "path": "/mnt/afs/old-run/step-1.pt",
        "bytes": 7,
        "mtime_ns": checkpoint.stat().st_mtime_ns,
    }


def test_release_relocation_keeps_checkpoint_index_fingerprint(tmp_path, monkeypatch):
    from pcad_extended import CONTRACT
    from pcad_extended.training.data import FinalRelease

    old = "/mnt/afs/retired-core"
    root = tmp_path / "core"
    indexes = root / "ready/indexes"
    indexes.mkdir(parents=True)
    mapping = tmp_path / "paths.json"
    mapping.write_text(json.dumps({"path_prefixes": {old: str(root)}}))
    monkeypatch.setenv("CAD_MLLM_PATH_MAP", str(mapping))
    (root / "TRANSFER_REPORT.json").write_text(
        json.dumps(
            {
                "status": "copy_and_representative_checks_complete",
                "successful_records": 3,
            }
        )
    )
    (root / "membership.json").write_text(
        json.dumps(
            {
                "contract": CONTRACT,
                "counts": {
                    split: {
                        "ready": 1,
                        "construction_actions": 1,
                        "supervised_actions": 2,
                    }
                    for split in ("train", "val", "test")
                },
            }
        )
    )
    original = {}
    for split in ("train", "val", "test"):
        row = {
            "source": "fixture",
            "record_key": split,
            "split": split,
            "status": "retained",
            "contract": CONTRACT,
            "actions": 1,
            "action_lengths": [4, 1],
            "path": f"{old}/records/{split}/a.json",
            "conditioning_coverage": {"rgb": True, "pointcloud_surface": True},
        }
        raw = (json.dumps(row) + "\n").encode()
        (indexes / f"{split}_records.jsonl").write_bytes(raw)
        original[split] = raw
    release = FinalRelease(old, old + "/ready/indexes")
    for split, raw in original.items():
        assert release.fingerprint[split] == hashlib.sha256(raw).hexdigest()
        assert release.path(release.rows[split][0]) == root / f"records/{split}/a.json"
        assert (indexes / f"{split}_records.jsonl").read_bytes() == raw
