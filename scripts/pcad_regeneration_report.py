"""Report current/complete regeneration stages and recovery against an old shard."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from pcad_extended.build.snapshots import dump


def category(reason):
    for value in (
        "missing_certified_terminal_step_locator",
        "terminal_multiple_or_unselected_unsampled_bodies",
        "FACE native rows do not have one-to-one CandidateKeys",
        "final_live_body_mismatch",
        "out_of_range",
    ):
        if value in (reason or ""):
            return value
    return reason or "retained"


def report(shard, previous=None):
    with (shard / "records.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    run = json.loads((shard / "run.json").read_text())
    complete = (shard / "complete.json").exists()
    stages = {
        key: sum(bool(r.get("stages", {}).get(key)) for r in rows)
        for key in ("pruned_json", "native", "supervision")
    }
    stage_filters = defaultdict(Counter)
    recovery = defaultdict(Counter)
    old = {}
    if previous:
        with (previous / "records.jsonl").open() as stream:
            old = {r["record_key"]: r for r in map(json.loads, stream)}
    for r in rows:
        if r["status"] == "filtered":
            stage_filters[r.get("stages", {}).get("stage", "input")][
                category(r["reason"])
            ] += 1
        if old:
            prior = old[r["record_key"]]
            group = category(prior.get("reason"))
            recovery[group]["processed"] += 1
            recovery[group][r["status"]] += 1
            for key in stages:
                recovery[group][key] += bool(r.get("stages", {}).get(key))
    retained = sum(r["status"] == "retained" for r in rows)
    out = dict(
        complete=complete,
        input=run["records"],
        processed=len(rows),
        workers=run["workers"],
        stages=stages,
        train_ready=retained,
        filtered=len(rows) - retained,
        retention_percent=100 * retained / len(rows) if rows else 0,
        stage_filters=dict(stage_filters),
        recovery_by_previous_reason=dict(recovery),
        multi_result={
            key: sum(
                bool(r.get("stages", {}).get(key))
                and r.get("stages", {}).get("result_bodies", 0) > 1
                for r in rows
            )
            for key in stages
        },
        pruned_actions=sum(r.get("stages", {}).get("removed_actions", 0) for r in rows),
    )
    if complete:
        out["seconds"] = json.loads((shard / "complete.json").read_text())["seconds"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = report(a.shard, a.previous)
    if a.output:
        dump(a.output, result)
    print(json.dumps(result, indent=2))
