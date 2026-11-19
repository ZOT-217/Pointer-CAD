import gzip, json
from pathlib import Path
import pytest
from scripts.compile_pre500k_contract import (
    read_compiled,
    write_record,
    FORMAT,
    restore_l5,
    l5_payload,
)
from scripts.sketch_v22_codec import CONTRACT_VERSION


def test_written_real_record_reference_positions_and_contract(tmp_path):
    root = Path(
        "/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103/experiments/compiler-01"
    )
    row = json.loads((root / "records.jsonl").read_text().splitlines()[0])
    p = read_compiled(root / row["path"])
    s = p["l4"]["supervision"]
    l5 = p["l5"]
    assert l5_payload(restore_l5(p)) == l5
    assert len(l5["input_ids"]) == len(l5["attention_mask"])
    assert len(l5["numeric_feedback"]) == len(s["numeric_sidecar"])
    assert all(
        x["v22"]["minimum"] == 1
        for x in s["parameter_targets"]
        if x["role"] == "ResultBodyOrdinal"
    )
    for a, t in zip(p["l4"]["pointer_associations"], s["pointer_targets"]):
        assert (
            a["position"] == t["position"]
            and a["proof"]["candidate"] == t["target_candidate"]
        )
    dest = tmp_path / "record.json.gz"
    write_record(p, dest)
    assert read_compiled(dest)["l5"] == l5
    with pytest.raises(FileExistsError):
        write_record(p, dest)
    p["numeric_contract_version"] = "old"
    other = tmp_path / "old.json.gz"
    write_record(p, other)
    with pytest.raises(ValueError, match="contract mismatch"):
        read_compiled(other)


def test_old_checkpoint_requires_explicit_operation_contract_upgrade():
    from types import SimpleNamespace
    from models.crs_pointercad.numeric_v22 import (
        require_operation_contract,
        enable_operation_contract,
    )

    model = SimpleNamespace(unified_config={"sketch": {}})
    with pytest.raises(ValueError, match="explicitly upgrade"):
        require_operation_contract(model)
    enable_operation_contract(model)
    require_operation_contract(model)
