"""Bounded real paired-action executor checks, GT versus saved predicted pointers."""

import json
from pathlib import Path
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.inference_v06 import continue_from_state
from scripts.validate_unified_program import Predictor
from scripts.infer_pointer_v06 import DEFAULT_B3, DEFAULT_CAD_PYTHON, _sample_alarm

O = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103")
C = O / "cohort/paired-real"
D = O / "experiment/paired-executor"
D.mkdir(exist_ok=True)
selection = json.load(open(C / "selection.json"))
jobs = json.load(open(C / "manifest.json"))["paired"]
gpu = json.load(open(O / "experiment/paired-gpu-fixed/results.json"))
results = []
for row, job, measured in zip(selection["records"], jobs, gpu):
    s = compile_sketch_v2(json.load(open(row["overlay"]))["supervision"])
    action = job["action"]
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
    for mode in ["GT", "predicted_pointer_fixed_GT_grammar_numeric_cardinality"]:
        ps = (
            gt
            if mode == "GT"
            else [{**t, **p} for t, p in zip(gt, measured["predicted_prefix"])]
        )
        dest = D / (row["identity"][1] + "-" + mode)
        try:
            with _sample_alarm(120):
                result = continue_from_state(
                    ["scripted-control"] * 8,
                    row["crs"],
                    dest,
                    prefix_actions=action,
                    predictor=Predictor({action: stream}, {action: ps}),
                    cad_python=DEFAULT_CAD_PYTHON,
                    b3_source=DEFAULT_B3,
                    max_actions=1,
                    max_atoms_per_action=1024,
                    grammar_runtime="sketch-v2",
                )
            trace = json.load(open(dest / "generation-trace.json"))
            entry = dict(
                identity=row["identity"],
                action=action,
                mode=mode,
                program_success=result.success,
                termination=trace["termination_reason"],
                failure=trace["failure"],
                action_committed=any(a["committed"] for a in trace["actions"]),
                export=trace["export"],
                trace=str(dest / "generation-trace.json"),
            )
        except Exception as e:
            entry = dict(
                identity=row["identity"], action=action, mode=mode, error=repr(e)
            )
        results.append(entry)
        (D / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(entry), flush=True)
