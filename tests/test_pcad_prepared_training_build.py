"""A prepared CRS unit can feed the actual action loader without a legacy overlay."""

import json
from types import SimpleNamespace

import cadquery2crs as cq
import numpy as np
import pytest
import torch
from PIL import Image
from cadquery2crs.cq_assets.storage import sha256_file
from cadquery2crs.dataset.split_guard import audit
from cadquery2crs.dataset import FORMAT
from cadquery2crs.dataset.records import prepare_record
from pcad_extended.training.data import Actions, FinalRelease
from cadquery2crs.production.pcad.merge import merge
from cadquery2crs.production.pcad.plan import prepare
from cadquery2crs.production.pcad.run_shard import worker


class ProcessorOutput(dict):
    def to(self, device):
        return ProcessorOutput({key: value.to(device) for key, value in self.items()})


class Processor:
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [0])

    def apply_chat_template(self, *args, **kwargs):
        return "fixture"

    def __call__(self, *, text, images, return_tensors):
        assert len(images) == 8
        return ProcessorOutput(input_ids=torch.tensor([[1, 2]]))


def test_prepared_units_feed_action_reader(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(cq.Workplane("XY").box(2, 3, 4).to_crs().to_dict()))
    rgb = tmp_path / "view.png"
    Image.new("RGB", (256, 256)).save(rgb)
    point = tmp_path / "points.npz"
    points = np.zeros((8192, 3), dtype=np.float32)
    points[:, 0] = np.arange(len(points))
    np.savez(point, points_cad_mm=points, normals=np.tile([0, 0, 1], (len(points), 1)))
    unit = tmp_path / "upstream"
    unit.mkdir()
    manifests = []
    for i, split in enumerate(("train", "val", "test")):
        assets = {
            "crs": {"path": str(source)},
            "rgb": [{"path": str(rgb), "view_index": view} for view in range(8)],
        }
        if split != "test":
            assets["pointcloud_surface"] = {"path": str(point)}
        relative = f"records/{i:06d}"
        record = prepare_record(
            dict(
                source="fixture",
                record_key=f"fixture:{i}",
                identity=[i],
                group_key=f"synthetic-{i}",
                split=split,
                assets=assets,
            ),
            unit / relative,
        )
        manifests.append({**record, "output_record": relative})
    (unit / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in manifests)
    )
    (unit / "complete.json").write_text(
        json.dumps(dict(format=FORMAT, records=3, counts={"prepared": 3}))
    )

    plan = tmp_path / "plan"
    frozen = tmp_path / "old-membership"
    frozen.write_text("")
    ledger = tmp_path / "split-ledger"
    audit(unit / "records.jsonl", [frozen], [], ledger)
    prepare([unit], plan, 1, split_ledger=ledger)
    shard = tmp_path / "shards" / "000"
    rows = [
        worker((json.loads(line), shard))
        for line in (plan / "shard-000.jsonl").read_text().splitlines()
    ]
    (shard / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from cadquery2crs.pipeline.unit_runner import manifest_identity

    (shard / "complete.json").write_text(
        json.dumps(
            dict(
                seconds=0,
                records=len(rows),
                records_sha256=sha256_file(shard / "records.jsonl"),
                counts={"retained": len(rows)},
                producer={"fixture": True},
                **manifest_identity(plan / "shard-000.jsonl"),
            )
        )
    )

    built = tmp_path / "build"
    report = merge(plan, shard.parent, built, training_conditioning="rgb-point")
    assert report["retained"]["test"]["records"] == 1
    assert report["training"]["counts"]["test"]["missing_conditioning"] == 1
    release = FinalRelease(built, built / "training-ready", use_point=True)
    assert release.counts["train"]["records"] == release.counts["val"]["records"] == 1
    assert release.rows["test"] == []
    assert not (built / "TRANSFER_REPORT.json").exists()
    assert release.rows["train"][0]["identity"] == [0]
    inputs, action, snapshot, native = Actions(
        release, "train", Processor(), "cpu"
    ).item(0, 1)[0]
    assert inputs["point_count"] == 128
    assert action["operation"] == "ExtrudeFeature"
    assert snapshot["step_index"] == 1
    assert native.is_dir()

    rgb_only = tmp_path / "rgb-only"
    merge(plan, shard.parent, rgb_only, training_conditioning="rgb")
    rgb_indexes = rgb_only / "training-ready"
    assert len(FinalRelease(rgb_only, rgb_indexes).rows["test"]) == 1
    with pytest.raises(ValueError, match="training_build_conditioning_mismatch"):
        FinalRelease(rgb_only, rgb_indexes, use_point=True)

    index = rgb_indexes / "train_records.jsonl"
    index.write_text(index.read_text().replace("fixture:0", "fixture:x"))
    with pytest.raises(ValueError, match="training_index_digest_changed"):
        FinalRelease(rgb_only, rgb_indexes)
    unguarded = tmp_path / "unguarded"
    prepare([unit], unguarded, 1)
    with pytest.raises(ValueError, match="training_merge_requires_split_ledger"):
        merge(unguarded, shard.parent, tmp_path / "bypass", training_conditioning="rgb")
