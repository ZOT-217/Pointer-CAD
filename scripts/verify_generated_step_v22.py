import json, sys
from pathlib import Path
import cadquery as cq

root = Path(
    "/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103"
)
p = root / "experiment/generation-joint60/ordinary-complete-program-B/generated.step"
shape = cq.importers.importStep(str(p)).val()
r = dict(
    path=str(p),
    protocol="B: predicted numeric, fixed GT grammar and pointers; no GT prefix history",
    checkpoint=str(root / "experiment/joint-04/step60.pt"),
    bytes=p.stat().st_size,
    valid=shape.isValid(),
    solids=len(shape.Solids()),
    volume_mm3=shape.Volume(),
)
(root / "metrics/predicted-numeric-STEP-readback60.json").write_text(
    json.dumps(r, indent=2)
)
print(json.dumps(r))
assert r["valid"] and r["solids"] > 0
