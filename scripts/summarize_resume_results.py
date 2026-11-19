"""Summaries preserve split/protocol and independent record units."""

import json, collections, random, statistics
from pathlib import Path

O = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103")


def mean(x):
    return sum(x) / len(x) if x else None


def record_means(rows, extract):
    d = collections.defaultdict(list)
    for r in rows:
        d[tuple(r["identity"])].extend(extract(r))
    return {k: mean(v) for k, v in d.items() if v}


r = [json.loads(l) for l in (O / "experiment/pointer-01/metrics.jsonl").open()]
man = json.load(
    open("/mnt/afs/L202500475/experiment/pointer-pre500k-20261102/cohort/manifest.json")
)
stressids = {tuple(x["identity"]) for x in man["stress"]}
out = {}
recordmetrics = {}
for arm in ["P0", "P1", "P2"]:
    updates = [
        x["step"]
        for x in r
        if x.get("phase") == "optimizer" and x.get("variant") == arm
    ]
    teach = [x for x in r if x.get("phase") == "teacher" and x.get("stage") == arm]
    edge = [m for x in teach for m in x["metrics"] if m["kind"] == "EDGE"]
    sing = [m for x in teach if x["slots"] == 1 for m in x["metrics"]]
    nontrivial = [
        m for x in teach if x["slots"] == 1 and x["bank"] > 1 for m in x["metrics"]
    ]
    rm = record_means(
        teach, lambda x: [m["hit1"] for m in x["metrics"] if m["kind"] == "EDGE"]
    )
    recordmetrics[arm] = rm
    out[arm] = dict(
        updates=max(updates, default=0),
        teacher_actions=len(teach),
        teacher_records=len({tuple(x["identity"]) for x in teach}),
        EDGE_slots=len(edge),
        EDGE_hit1=mean([m["hit1"] for m in edge]),
        EDGE_hit5=mean([m["hit5"] for m in edge]),
        EDGE_record_macro_hit1=mean(list(rm.values())),
        EDGE_records=len(rm),
        single_pointer_hit1=mean([float(m["strict_hit1"]) for m in sing]),
        single_pointer_slots=len(sing),
        single_pointer_nontrivial_hit1=mean(
            [float(m["strict_hit1"]) for m in nontrivial]
        ),
        single_pointer_nontrivial_slots=len(nontrivial),
        decode={},
    )
    dec = [x for x in r if x.get("phase") == "decode" and x.get("stage") == arm]
    for subset in ["heldout", "stress"]:
        for prefix in ["gt", "predicted"]:
            rows = [
                x
                for x in dec
                if (tuple(x["identity"]) in stressids) == (subset == "stress")
                and x["prefix"] == prefix
            ]
            sets = [s for x in rows for s in x["sets"]]
            out[arm]["decode"][subset + "/" + prefix] = dict(
                actions=len(rows),
                records=len({tuple(x["identity"]) for x in rows}),
                precision=mean([s["precision"] for s in sets]),
                recall=mean([s["recall"] for s in sets]),
                exact=mean([float(s["exact"]) for s in sets]),
                duplicates=sum(s["duplicates"] for s in sets),
                termination="fixed GT grammar/cardinality; not free-running",
            )
    out[arm]["largest_bank"] = [
        {k: x[k] for k in ["identity", "action", "bank", "slots", "prefix", "sets"]}
        for x in dec
        if x["bank"] == 20445
    ]
    out[arm]["decode_failures"] = [
        x for x in r if x.get("phase") == "decode_failure" and x.get("stage") == arm
    ]
contrasts = {}
for lhs, rhs in [("P1", "P0"), ("P2", "P1")]:
    ids = sorted(set(recordmetrics[lhs]) & set(recordmetrics[rhs]))
    delta = [recordmetrics[lhs][k] - recordmetrics[rhs][k] for k in ids]
    if delta:
        rng = random.Random(173)
        boots = sorted(mean([rng.choice(delta) for _ in delta]) for _ in range(2000))
        contrasts[lhs + "-" + rhs] = dict(
            independent_records=len(delta),
            EDGE_record_macro_hit1_difference=mean(delta),
            paired_record_bootstrap_95=[boots[50], boots[1949]],
            records_improved=sum(x > 0 for x in delta),
            records_regressed=sum(x < 0 for x in delta),
            note="diagnostic small cohort; no multiple-comparison adjustment",
        )
result = dict(
    arms=out,
    contrasts=contrasts,
    optimizer_updates_completed=sum(x["updates"] for x in out.values()),
    paired_smoke_additional_updates=5,
    all_pointer_related_updates_including_smoke=sum(x["updates"] for x in out.values())
    + 5,
)
(O / "experiment/pointer-summary.json").write_text(json.dumps(result, indent=2))
print(
    json.dumps(
        {
            a: {
                k: v
                for k, v in x.items()
                if k not in ["largest_bank", "decode_failures"]
            }
            for a, x in out.items()
        },
        indent=2,
    )
)
print(json.dumps(contrasts, indent=2))
