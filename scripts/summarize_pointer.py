import json, collections
from pathlib import Path

p = Path(
    "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/experiments/pointer-01/metrics.jsonl"
)
r = [json.loads(x) for x in p.open()]
summary = {}
for v in ["P0", "P1", "P2"]:
    t = [x for x in r if x.get("phase") == "teacher" and x.get("stage") == v]
    # aggregate slot metrics
    slots = [m for x in t for m in x.get("metrics", [])]
    dec = [x for x in r if x.get("phase") == "decode" and x.get("stage") == v]
    sets = [s for x in dec for s in x.get("sets", [])]
    summary[v] = dict(
        updates=max(
            [
                x["step"]
                for x in r
                if x.get("phase") == "optimizer" and x.get("variant") == v
            ]
            or [0]
        ),
        teacher_records=len(t),
        slots=len(slots),
        edge_hit1=sum(x["hit1"] for x in slots if x["kind"] == "EDGE")
        / max(1, sum(x["kind"] == "EDGE" for x in slots)),
        edge_hit5=sum(x["hit5"] for x in slots if x["kind"] == "EDGE")
        / max(1, sum(x["kind"] == "EDGE" for x in slots)),
        edge_recall10=sum(x["recall10"] for x in slots if x["kind"] == "EDGE")
        / max(1, sum(x["kind"] == "EDGE" for x in slots)),
        decode_records=len(dec),
        set_recall=sum(x["recall"] for x in sets) / max(1, len(sets)),
        set_precision=sum(x["precision"] for x in sets) / max(1, len(sets)),
        exact=sum(x["exact"] for x in sets) / max(1, len(sets)),
        large_bank=[
            dict(
                identity=x["identity"],
                bank=x["bank"],
                prefix=x["prefix"],
                recall10=sum(z["recall10"] for z in x["slots_metrics"])
                / max(1, len(x["slots_metrics"])),
                set=x["sets"],
            )
            for x in dec
            if x["bank"] >= 10000
        ][:4],
    )
print(json.dumps(summary, indent=2))
(p.parent / "summary.json").write_text(json.dumps(summary, indent=2))
