#!/usr/bin/env python3
import json
from pathlib import Path

W = Path("/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k")
s = json.loads((W / "transfer/derived/selection.json").read_text())
assert len(s["records"]) == 25496
assert sum(r["actions"] for r in s["records"]) == s["actions_per_epoch"] == 500003
assert len(s["development_records"]) == 512 and len(s["validation_records"]) == 128
assert (
    len(
        {
            tuple(r["identity"])
            for k in ["records", "development_records", "validation_records"]
            for r in s[k]
        }
    )
    == 26136
)
assert (500003 + 15) // 16 * 2 == 62502
for k in ["records", "development_records", "validation_records"]:
    for r in s[k]:
        for path in [
            Path(s["overlay_root"]) / r["overlay"],
            Path(r["native_record"]),
            Path(r["image_manifest"]),
        ]:
            assert path.is_relative_to(W), path
print(
    json.dumps(
        dict(
            train_records=25496,
            train_actions=500003,
            updates_per_epoch=31251,
            total_updates=62502,
            paths_confined=True,
        )
    )
)
