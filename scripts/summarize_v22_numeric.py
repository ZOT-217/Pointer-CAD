"""Aggregate raw per-site evidence; retain teacher-prefix vs free distinction."""

import json
from pathlib import Path
from collections import defaultdict

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
out = {}
for experiment in ["numeric-01", "joint-03", "joint-04"]:
    root = R / "experiment" / experiment
    if not (root / "metrics.jsonl").exists():
        continue
    logs = [json.loads(x) for x in (root / "metrics.jsonl").read_text().splitlines()]
    unique = {}
    for r in logs:
        if r["phase"] == "eval" and r["stage"] == "final":
            unique[(r["split"], tuple(r["identity"]), r["action"])] = r
    summary = {}
    for split in ["train", "heldout"]:
        rows = [r for (sp, _, _), r in unique.items() if sp == split]
        groups = defaultdict(list)
        sequences = []
        for row in rows:
            knotgroups = defaultdict(list)
            for site in json.load(open(root / row["details"])):
                groups[site["label"]].append(site)
                if site["role"] in ("knot_initial", "knot_step"):
                    knotgroups[site["path"].rsplit("[", 1)[0]].append(site)
            for path, ss in knotgroups.items():
                v = [s["sequential_knot_prediction"] for s in ss]
                gt = [s["target"] for s in ss]
                valid = all(x is not None for x in v) and all(
                    a <= b for a, b in zip(v, v[1:])
                )
                sequences.append(
                    dict(
                        identity=row["identity"],
                        action=row["action"],
                        path=path,
                        count=len(v),
                        valid=valid,
                        all_equal=len(set(v)) == 1,
                        repeat_pattern_exact=[a == b for a, b in zip(v, v[1:])]
                        == [a == b for a, b in zip(gt, gt[1:])],
                        mae=sum(abs(a - b) for a, b in zip(v, gt)) / len(v)
                        if valid
                        else None,
                    )
                )
        summary[split] = dict(
            records=len(rows),
            roles={
                role: dict(
                    n=len(ss),
                    mae=sum(abs(s["prediction"] - s["target"]) for s in ss) / len(ss),
                    exact=sum(s["prediction"] == s["target"] for s in ss) / len(ss),
                    loss=sum(s["loss"] for s in ss) / len(ss),
                    positive_validity=sum(s["prediction"] > 0 for s in ss) / len(ss)
                    if role.startswith("positive_")
                    else None,
                )
                for role, ss in groups.items()
            },
            knots=dict(
                sequences=len(sequences),
                nondecreasing=sum(x["valid"] for x in sequences),
                all_equal=sum(x["all_equal"] for x in sequences),
                repeat_pattern_exact=sum(x["repeat_pattern_exact"] for x in sequences),
                sequential_mae=sum(
                    x["mae"] * x["count"] for x in sequences if x["mae"] is not None
                )
                / max(1, sum(x["count"] for x in sequences if x["mae"] is not None)),
                scope="GT-prefix logits, predicted knot accumulation at fixed GT count; not free-running",
            ),
            knot_sequences=sequences,
        )
    out[experiment] = summary
(R / "metrics/numeric-summary.json").write_text(json.dumps(out, indent=2))
print(
    json.dumps(
        {
            e: {
                s: {k: v for k, v in m.items() if k != "knot_sequences"}
                for s, m in splits.items()
            }
            for e, splits in out.items()
        },
        indent=2,
    )
)
