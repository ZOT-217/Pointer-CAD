"""Only the 12 existing CRS fixtures; construct NURBS edges, no model/data replay."""

import json, sys
from pathlib import Path
import cadquery as cq
from scripts.sketch_v22_codec import serialize_curve, parse_curve
from scripts.sketch_v22_occ import _make_nurbs_edge

ROOT = Path(
    "/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103"
)


def curves(x):
    if isinstance(x, dict):
        if x.get("type") == "NurbsCurve3D":
            yield x
        for v in x.values():
            yield from curves(v)
    elif isinstance(x, list):
        for v in x:
            yield from curves(v)


rows = []
for split, rs in json.load(
    open(
        "/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort/manifest.json"
    )
).items():
    for r in rs:
        for i, c in enumerate(curves(json.load(open(r["selection"]["crs"])))):
            entry = dict(
                identity=r["identity"],
                split=split,
                curve_index=i,
                degree=c["degree"],
                cp=len(c["control_points"]),
                knots=len(c["knots"]),
            )
            try:
                transform = lambda p: cq.Vector(p["x"], p["y"], p["z"])
                a = _make_nurbs_edge(c, transform)
                b = _make_nurbs_edge(parse_curve(serialize_curve(c)), transform)
                entry.update(
                    valid=bool(a.isValid() and b.isValid()),
                    length_delta=abs(a.Length() - b.Length()),
                    length=a.Length(),
                )
            except Exception as e:
                entry.update(valid=False, error=repr(e))
            rows.append(entry)
(ROOT / "metrics/occ-roundtrip.json").write_text(json.dumps(rows, indent=2))
print(
    json.dumps(
        dict(
            curves=len(rows),
            valid=sum(r["valid"] for r in rows),
            max_length_delta=max((r.get("length_delta", 0) for r in rows)),
            failures=[r for r in rows if not r["valid"]],
        )
    )
)
