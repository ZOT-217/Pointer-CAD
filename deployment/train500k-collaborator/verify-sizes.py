#!/usr/bin/env python3
import json
from pathlib import Path

W = Path("/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k")
total = count = 0
for origin in ["efs", "aoss"]:
    for line in (W / "transfer" / f"{origin}-record-sizes.jsonl").open():
        row = json.loads(line)
        for f in row["files"]:
            p = W / "assets" / origin / f["path"]
            expected = f["bytes"]
            if f["path"].endswith("/scripts/pointer_v05_scaleup_common.py"):
                expected += (
                    len("import os\n") + len('os.environ.get("B4_V06_MODEL_DIR", ') + 1
                )
            runtime_prefix = "Pointer-CAD-bplus-v06-train500k-actions-20261026/"
            relative = f["path"].removeprefix(runtime_prefix)
            if f["path"].startswith(runtime_prefix) and relative in {
                "scripts/pointer_v06_batching.py",
                "models/crs_pointercad/brep_bridge.py",
            }:
                override = W / "transfer/runtime-extra" / relative
                if override.exists():
                    expected = override.stat().st_size
                    assert p.read_bytes() == override.read_bytes(), str(p)
            assert p.stat().st_size == expected, str(p)
            total += f["bytes"]
            count += 1
result = dict(
    verified_files=count,
    verified_bytes=total,
    method="existence and size, no full hashes",
)
(W / "transfer/verified-sizes.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
