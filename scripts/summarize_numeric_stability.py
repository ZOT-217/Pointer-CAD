"""Fixed-site micro and record-macro metrics from persisted probe evidence."""

import json, statistics, math
from pathlib import Path
from collections import defaultdict

R = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")
summary = {}
for arm in ["S0", "S1", "S2"]:
    d = R / "experiment" / arm
    p = d / "metrics.jsonl"
    if not p.exists():
        continue
    logs = [dict(json.loads(x), _directory=str(d)) for x in p.read_text().splitlines()]
    if arm == "S2" and (R / "experiment/S2-confirm/metrics.jsonl").exists():
        cd = R / "experiment/S2-confirm"
        for line in (cd / "metrics.jsonl").read_text().splitlines():
            entry = dict(json.loads(line), _directory=str(cd))
            if entry.get("stage") == "initial":
                entry["stage"] = "step66_resume"
            logs.append(entry)
    groups = defaultdict(dict)
    for x in logs:
        if x["phase"] == "eval":
            groups[x["stage"], x["split"]][(tuple(x["identity"]), x["action"])] = x
    metrics = {}
    for (stage, split), rows in groups.items():
        byrole = defaultdict(list)
        knots = defaultdict(list)
        coords = defaultdict(list)
        perrecord = defaultdict(list)
        for key, row in rows.items():
            details = json.load(open(Path(row["_directory"]) / row["details"]))
            for v in details:
                byrole[v["label"]].append(v)
                if v["role"] == "signed_length":
                    coords[key[0]].append(v)
                if v["role"].startswith("knot_"):
                    knots[(key, v["path"].rsplit("[", 1)[0])].append(v)
        result = {}
        for role, vs in byrole.items():
            pred = [v["prediction"] for v in vs]
            err = [abs(v["prediction"] - v["target"]) for v in vs]
            result[role] = {
                "sites": len(vs),
                "prediction_mean": statistics.mean(pred),
                "prediction_variance": statistics.pvariance(pred),
                "target_mean": statistics.mean(v["target"] for v in vs),
                "site_micro_mae": statistics.mean(err),
                "mean_loss": statistics.mean(v["loss"] for v in vs),
                "exact": sum(e == 0 for e in err) / len(err),
                "finite": all(math.isfinite(x) for x in pred),
            }
            if role.endswith("count"):
                result[role]["causal_count_validity"] = sum(
                    v["prediction"].is_integer()
                    and v.get("minimum", 0) <= v["prediction"] <= 65535
                    for v in vs
                ) / len(vs)
            if role in ["positive_length", "positive_weight", "nonnegative_length"]:
                result[role]["physical_sign_validity"] = sum(
                    v > 0 if role != "nonnegative_length" else v >= 0 for v in pred
                ) / len(pred)
        record_errors = [
            statistics.mean(abs(x["prediction"] - x["target"]) for x in vs)
            for vs in coords.values()
        ]
        result["coordinates"] = {
            "records": len(coords),
            "record_macro_mae": statistics.mean(record_errors)
            if record_errors
            else None,
            "site_micro_mae": result.get("signed_length", {}).get("site_micro_mae"),
            "record_means": {
                k[1]: statistics.mean(x["prediction"] for x in vs)
                for k, vs in coords.items()
            },
        }
        patterns = []
        decisions = []
        errors = []
        for key, vs in knots.items():
            vs = sorted(vs, key=lambda x: int(x["path"].rsplit("[", 1)[1].rstrip("]")))
            ys = [v["sequential_knot_prediction"] for v in vs]
            if any(v is None for v in ys):
                patterns.append(False)
                continue
            truth = [a["target"] == b["target"] for a, b in zip(vs, vs[1:])]
            pred = [a == b for a, b in zip(ys, ys[1:])]
            patterns.append(truth == pred)
            decisions.extend(a == b for a, b in zip(truth, pred))
            errors.extend(abs(y - v["target"]) for y, v in zip(ys, vs))
        result["knot_patterns"] = {
            "curves": len(patterns),
            "exact_pattern": sum(patterns) / len(patterns) if patterns else None,
            "repeat_advance_site_accuracy": sum(decisions) / len(decisions)
            if decisions
            else None,
            "sequential_knot_mae": statistics.mean(errors) if errors else None,
            "scope": "GT prefix logits, fixed GT count, predicted accumulation",
        }
        metrics[stage + "/" + split] = result
    steps = [x for x in logs if x["phase"] == "optimizer"]
    summary[arm] = {
        "updates": len(steps),
        "complete": bool(logs) and logs[-1]["phase"] == "complete",
        "metrics": metrics,
        "gradients": [
            {k: x[k] for k in ["step", "gradient_norm", "gradients", "components"]}
            for x in steps
        ],
        "scalar_updates": [x for x in logs if x["phase"] == "scalar_update"],
        "optimizer_groups": next(
            (x["groups"] for x in logs if x["phase"] == "optimizer_groups"), None
        ),
    }
(R / "metrics/stability-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for arm, x in summary.items():
    print(arm, "updates", x["updates"], "complete", x["complete"])
    for stage, v in x["metrics"].items():
        print(stage, v["coordinates"])
