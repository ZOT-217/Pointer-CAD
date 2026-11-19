"""Three existing affected operation fixtures, transformed GT values, CPU CAD only."""

import json, copy
from pathlib import Path
from scripts.compile_pre500k_contract import (
    compile_overlay,
    read_json,
    positive_decode,
    nonnegative_decode,
)
from scripts.validate_unified_program import Predictor
from scripts.infer_pointer_v06 import _sample_alarm, DEFAULT_B3, DEFAULT_CAD_PYTHON
from models.crs_pointercad.inference_v06 import continue_from_state

R = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")
out = R / "experiment/executor"
out.mkdir(exist_ok=True)


class CheckedGT(Predictor):
    sketch_version = "sketch-v2.2"

    def __init__(self, streams, pointers, sites):
        super().__init__(streams, pointers)
        self.sites = sites
        self.checked = []

    def start_action(self, snapshot, summary):
        super().start_action(snapshot, summary)
        self.action = summary["action_index"]

    def numeric_atom(self, kind, **kwargs):
        x = self.sites.get((self.action, self.offset))
        if x and x["v22"].get("parameter_role"):
            assert kwargs["structured_context"]["role"] == x["v22"]["role"], (kwargs, x)
            self.checked.append(x["v22"]["parameter_role"])
        return super().numeric_atom(kind)


rows = json.load(open(R / "configs/contract-cohort.json"))["records"]
jobs = []
for sample, op in [
    ("sample-13130", "ChamferFeature"),
    ("sample-67702", "ShellFeature"),
    ("sample-13130", "ExtrudeFeature"),
]:
    row = next(x for x in rows if x["identity"][1] == sample)
    crs = read_json(row["assets"]["crs"])
    a = next(
        i
        for i, x in enumerate(crs["sequence"])
        if crs["features"][x["feature"]]["type"] == op
    )
    jobs.append((row, crs, a, op))
results = []
for row, crs, a, op in jobs:
    dest = out / (row["identity"][1] + "-" + op)
    dest.mkdir(exist_ok=True)
    (dest / "input-crs.json").write_text(json.dumps(crs))
    s = compile_overlay(read_json(row["assets"]["existing_bplus"]))["supervision"]
    tokens = s["command"]["tokens"][:]
    bounds = s["command"]["action_boundaries"]
    sites = {}
    for x in s["numeric_sidecar"]:
        p = x["v22"]
        v = x["value"]
        if p["role"] == "positive_length":
            tokens[x["position"]] = repr(positive_decode(p["target"], 0.1))
        elif p["role"] == "nonnegative_length":
            tokens[x["position"]] = repr(nonnegative_decode(p["target"]))
        sites[
            (x["action_index"], x["position"] - bounds[x["action_index"]]["start"])
        ] = x
    streams = {b["action_index"]: tuple(tokens[b["start"] : b["end"]]) for b in bounds}
    streams[len(bounds) - 1] = tuple(tokens[bounds[-1]["start"] :])
    pointers = {
        i: [p for p in s["pointer_targets"] if p["action_index"] == i] for i in streams
    }
    pred = CheckedGT(streams, pointers, sites)
    try:
        with _sample_alarm(60):
            result = continue_from_state(
                ["GT-contract"] * 8,
                dest / "input-crs.json",
                dest / "run",
                prefix_actions=a,
                predictor=pred,
                cad_python=DEFAULT_CAD_PYTHON,
                b3_source=DEFAULT_B3,
                max_actions=1,
                max_atoms_per_action=8192,
                grammar_runtime="sketch-v22",
            )
        trace = json.load(open(dest / "run/generation-trace.json"))
        entry = dict(
            identity=row["identity"],
            operation=op,
            action=a,
            commits=sum(x["committed"] for x in trace["actions"]),
            failure=trace["failure"],
            termination=trace["termination_reason"],
            checked_roles=pred.checked,
            protocol="GT structure/pointers and inverse-transformed physical operation numbers; no model generation",
        )
    except Exception as e:
        entry = dict(
            identity=row["identity"],
            operation=op,
            action=a,
            error=repr(e),
            checked_roles=pred.checked,
        )
    results.append(entry)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(entry), flush=True)
