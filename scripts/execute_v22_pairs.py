"""Executor check of saved predicted topology-masked choices; GT other fields."""

import argparse, json
from pathlib import Path
from models.crs_pointercad.sketch_v22 import compile_sketch_v22
from models.crs_pointercad.inference_v06 import continue_from_state
from scripts.validate_unified_program import Predictor
from scripts.infer_pointer_v06 import DEFAULT_B3, DEFAULT_CAD_PYTHON, _sample_alarm


class V22(Predictor):
    sketch_version = "sketch-v2.2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    selection = json.load(open(a.cohort / "selection.json"))
    rows = {tuple(r["identity"]): r for r in selection["records"]}
    results = []
    for measured in json.load(open(a.predictions)):
        row = rows[tuple(measured["identity"])]
        s = compile_sketch_v22(json.load(open(row["overlay"]))["supervision"])
        action = measured["action"]
        b = next(
            b for b in s["command"]["action_boundaries"] if b["action_index"] == action
        )
        tokens = s["command"]["tokens"]
        stream = tuple(
            tokens[b["start"] : b["end"]]
            if action + 1 < row["actions"]
            else tokens[b["start"] :]
        )
        gt = [p for p in s["pointer_targets"] if p["action_index"] == action]
        ps = [{**t, **p} for t, p in zip(gt, measured["predicted_prefix"])]
        dest = a.output / row["identity"][1]
        try:
            with _sample_alarm(120):
                result = continue_from_state(
                    ["fixed-GT-control"] * 8,
                    row["crs"],
                    dest,
                    prefix_actions=action,
                    predictor=V22({action: stream}, {action: ps}),
                    cad_python=DEFAULT_CAD_PYTHON,
                    b3_source=DEFAULT_B3,
                    max_actions=1,
                    max_atoms_per_action=1024,
                    grammar_runtime="sketch-v22",
                )
            trace = json.load(open(dest / "generation-trace.json"))
            entry = dict(
                identity=row["identity"],
                action=action,
                protocol="predicted EDGE-FACE; fixed GT grammar/numeric/cardinality and history",
                success=result.success,
                termination=trace["termination_reason"],
                failure=trace["failure"],
                action_committed=any(x["committed"] for x in trace["actions"]),
                export=trace["export"],
                trace=str(dest / "generation-trace.json"),
            )
        except Exception as e:
            entry = dict(identity=row["identity"], action=action, error=repr(e))
        results.append(entry)
        (a.output / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
