import json, math
from pathlib import Path
from scripts.sketch_v22_codec import serialize_curve, parse_curve
from models.crs_pointercad.sketch_v22 import compile_sketch_v22
from models.crs_pointercad.sketch_v2 import compile_sketch_v2

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
M = json.load(
    open(
        "/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort/manifest.json"
    )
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
for split, records in M.items():
    for row in records:
        selection = row["selection"]
        crs = json.load(open(selection["crs"]))
        raw = json.load(open(selection["overlay"]))["supervision"]
        a = compile_sketch_v2(raw)
        b = compile_sketch_v22(raw)
        assert (
            a["command"] == b["command"]
            and a["pointer_targets"] == b["pointer_targets"]
            and a["candidate_banks"] == b["candidate_banks"]
            and a["position_map"] == b["position_map"]
        )
        error = 0
        repeat_ok = True
        count = 0
        periodic = nonunit = 0
        cpmax = kmax = 0
        for c in curves(crs):
            back = parse_curve(serialize_curve(c))
            count += 1
            error = max(
                error, max(abs(x - y) for x, y in zip(c["knots"], back["knots"]))
            )
            cpmax = max(cpmax, len(c["control_points"]))
            kmax = max(kmax, len(c["knots"]))
            assert (
                c["degree"] == back["degree"]
                and c["control_points"] == back["control_points"]
                and c["weights"] == back["weights"]
                and c["is_periodic"] == back["is_periodic"]
            )
            assert len(c["knots"]) == len(back["knots"])
            assert [x == y for x, y in zip(c["knots"], c["knots"][1:])] == [
                x == y for x, y in zip(back["knots"], back["knots"][1:])
            ]
            periodic += c["is_periodic"]
            nonunit += sum(x != 1 for x in c["weights"])
        rows.append(
            dict(
                identity=row["identity"],
                split=split,
                curves=count,
                max_knot_error=error,
                exact_repeated_structure=True,
                max_cp_count=cpmax,
                max_knot_count=kmax,
                periodic=periodic,
                nonunit_weights=nonunit,
                legacy_atom_action_source_pointer_maps_unchanged=True,
            )
        )
(R / "metrics/roundtrip.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
