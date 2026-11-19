import json
from pathlib import Path
from zipfile import ZipFile

from scripts.check_provisional_v2_encoder_coverage import scan
from scripts.check_provisional_v2_launch import source_matches_current


def test_scan_rejects_unknown_geometry_before_training(tmp_path):
    record_id = "r"
    folder = tmp_path / "records" / record_id
    folder.mkdir(parents=True)
    state = {
        "step_index": 0,
        "references": {"k": {"geometry": {"type": "NurbsSurface", "u_degree": 2}}},
        "sketch_references": {},
        "profiles": {},
    }
    with ZipFile(folder / "record.pack", "w") as archive:
        archive.writestr("step-000000/state.json", json.dumps(state))
    entry = {"identity": ["dataset", "sample", "000", "v000"], "record_id": record_id}
    result = scan([entry], [(tuple(entry["identity"]), 0)], tmp_path)
    assert result["status"] == "PASS"
    assert result["types"]["resolved"] == {"NurbsSurface": 1}
    state["references"]["k"]["geometry"]["type"] = "UnknownSurface"
    with ZipFile(folder / "record.pack", "w") as archive:
        archive.writestr("step-000000/state.json", json.dumps(state))
    result = scan([entry], [(tuple(entry["identity"]), 0)], tmp_path)
    assert result["status"] == "FAIL"
    assert result["unsupported_first_20"][0]["type"] == "UnknownSurface"


def test_old_stage_a_checkpoint_cannot_authorize_changed_encoder():
    assert not source_matches_current({"source_sha256": {}})
