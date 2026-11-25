"""Shard planning and collection must preserve upstream membership and splits."""

import json
from unittest.mock import patch

import pytest
from cadquery2crs.dataset import FORMAT
from cadquery2crs.production.pcad.merge import merge
from cadquery2crs.production.pcad.plan import prepare, prepared_rows
from cadquery2crs.production.pcad.run_shard import worker


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def row(source="cq", split="train"):
    return dict(
        source=source,
        record_key="example",
        split=split,
        action_count=1,
        format=FORMAT,
        status="prepared",
    )


def upstream(unit, *rows):
    unit.mkdir(exist_ok=True)
    write_rows(unit / "records.jsonl", *rows)
    (unit / "complete.json").write_text(
        json.dumps(
            dict(format=FORMAT, records=len(rows), counts={"prepared": len(rows)})
        )
    )
    return unit


def test_read_rejects_incomplete_or_inconsistent_unit(tmp_path):
    unit = upstream(tmp_path / "unit", row())
    records = unit / "records.jsonl"
    write_rows(records)
    with pytest.raises(ValueError, match="upstream_unit_count_mismatch"):
        prepare([unit], tmp_path / "plan", 1)
    (unit / "complete.json").unlink()
    with pytest.raises(ValueError, match="upstream_unit_incomplete"):
        prepared_rows(records)


def test_plan_preserves_splits_and_keys_are_scoped_to_source(tmp_path):
    a = upstream(tmp_path / "a", row())
    b = upstream(tmp_path / "b", row(source="ce", split="val"))
    plan = tmp_path / "plan"
    result = prepare([a, b], plan, 1)
    assert result["counts"] == {
        "train": {"records": 1, "actions": 1},
        "val": {"records": 1, "actions": 1},
        "test": {"records": 0, "actions": 0},
    }
    assert [
        json.loads(line)["split"]
        for line in (plan / "shard-000.jsonl").read_text().splitlines()
    ] == ["train", "val"]
    upstream(b, row(split="val"))
    with pytest.raises(ValueError, match="duplicate_source_membership"):
        prepare([a, b], tmp_path / "duplicate-plan", 1)


@pytest.mark.parametrize(
    ("change", "error"),
    [({"source": "ce"}, "identity_changed"), ({"split": "val"}, "split_changed")],
)
def test_worker_rejects_manifest_changes(tmp_path, change, error):
    original = row()
    unit = upstream(tmp_path / "upstream", original)
    plan = tmp_path / "plan"
    prepare([unit], plan, 1)
    member = json.loads((plan / "shard-000.jsonl").read_text())
    payload = json.dumps({**original, **change}).ljust(
        member["source_index"]["size"] - 1
    )
    (unit / "records.jsonl").write_text(payload + "\n")
    with patch(
        "cadquery2crs.production.pcad.run_shard.compile_record"
    ) as compile_record:
        with pytest.raises(ValueError, match=f"source_index_{error}"):
            worker((member, tmp_path / "unit"))
        compile_record.assert_not_called()


def test_merge_rejects_changed_split(tmp_path):
    unit = upstream(tmp_path / "upstream", row())
    plan = tmp_path / "plan"
    prepare([unit], plan, 1)
    folder = tmp_path / "shards" / "000"
    folder.mkdir(parents=True)
    (folder / "complete.json").write_text('{"seconds": 0}')
    write_rows(folder / "records.jsonl", row(split="val"))
    with pytest.raises(ValueError, match="shard_membership_mismatch"):
        merge(plan, folder.parent, tmp_path / "merged")
