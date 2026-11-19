"""Read-only numeric semantics/GT geometry evidence from recovered real cohort."""

import json, subprocess, collections
from pathlib import Path
import torch
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.numeric_v2 import NumericTargetConfig

O = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103")
M = Path(
    "/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort/manifest.json"
)
m = json.loads(M.read_text())
cfg = NumericTargetConfig(
    "T1",
    dict(
        length=0.1,
        angle=3.141592653589793,
        direction=1.0,
        scalar=1.0,
        integer=1.0,
        weight=1.0,
        knot=10.0,
    ),
    dict(knot="asinh", weight="log"),
)
worker = subprocess.Popen(
    [
        "/root/miniconda/envs/cadquery2crs/bin/python",
        "-u",
        "scripts/unified_geometry_worker.py",
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=open(O / "experiment/gt-geometry-worker.log", "w"),
    text=True,
)
results = []
try:
    for split, rows in m.items():
        for r in rows:
            old = json.load(open(r["selection"]["overlay"]))["supervision"]
            new = compile_sketch_v2(old)
            curves = r["curves"]
            knots = [v for c in curves for v in c["knots"]]
            x = torch.tensor(knots)
            back = cfg.decode(cfg.encode(x, ["knot"] * len(x)), ["knot"] * len(x))
            assert new["candidate_banks"] == old["candidate_banks"]
            assert all(
                x["target_candidate"] == y["target_candidate"]
                and y["position"] == new["position_map"]["boundaries"][x["position"]]
                for x, y in zip(old["pointer_targets"], new["pointer_targets"])
            )
            entry = dict(
                identity=r["identity"],
                split=split,
                knot_roundtrip_max_abs=float((x - back).abs().max()),
                periodic=sum(bool(c["periodic"]) for c in curves),
                repeated_knots=sum(
                    len(c["knots"]) - len(set(c["knots"])) for c in curves
                ),
                all_nonunit_weights=sum(c["nonunit_weights"] for c in curves),
                candidate_keys_preserved=True,
                source_positions_remapped=True,
            )
            for b in new["command"]["action_boundaries"]:
                tokens = new["command"]["tokens"][b["start"] : b["end"]]
                if b["action_index"] == 0 and "<nurbs>" in tokens:
                    worker.stdin.write(
                        json.dumps(dict(tokens=tokens, execute=True)) + "\n"
                    )
                    worker.stdin.flush()
                    g = json.loads(worker.stdout.readline())
                    g.pop("sampled_points_mm", None)
                    entry["GT_first_action_geometry"] = g
            results.append(entry)
            (O / "experiment/numeric-semantics.json").write_text(
                json.dumps(results, indent=2)
            )
            print(json.dumps(entry), flush=True)
finally:
    worker.stdin.close()
    worker.wait(timeout=30)
