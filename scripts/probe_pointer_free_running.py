#!/usr/bin/env python3
"""Bounded live CAD continuation: every new grammar/numeric/pointer is predicted.

The historical checkpoint is explicitly diagnostic; no GT list size or future
operation is passed to the predictor or to its stopping rule.
"""

import argparse, json
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoProcessor
from models.crs_pointercad.images import Stage2ImageManifest
from models.crs_pointercad.inference_v06 import ModelPredictorV06, continue_from_state
from models.crs_pointercad.selection import configure_pointer, selection_role
from scripts.infer_pointer_v06 import (
    load_model,
    _sample_alarm,
    DEFAULT_B3,
    DEFAULT_CAD_PYTHON,
)
from scripts.pointer_v05_scaleup_common import MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=180)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    free, _ = torch.cuda.mem_get_info()
    if free < 28 * 2**30:
        raise RuntimeError("GPU busy")
    model, labels, step = load_model(a.checkpoint, torch.device("cuda"))
    configure_pointer(model, "P1")
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    s = json.loads((a.cohort / "selection.json").read_text())
    allrows = s["records"] + s["development_records"]
    results = []
    for name, prefix in [("sample-23003", 3), ("sample-11628", 5)]:
        r = next(r for r in allrows if r["identity"][1] == name)
        images = Stage2ImageManifest(r["image_manifest"]).paths_for(r["identity"])
        crs = Path(r["native_record"]).parents[2] / "representations/crs.json"
        dest = a.output / name
        predictor = ModelPredictorV06(
            model, processor, labels, max_qwen_tokens=8192, use_cache=True
        )
        with _sample_alarm(a.seconds):
            result = continue_from_state(
                images,
                crs,
                dest,
                prefix_actions=prefix,
                predictor=predictor,
                cad_python=DEFAULT_CAD_PYTHON,
                b3_source=DEFAULT_B3,
                max_actions=1,
                max_atoms_per_action=512,
                grammar_runtime="cached",
            )
        trace = (
            json.loads(Path(result.trace_path).read_text())
            if hasattr(result, "trace_path")
            else json.loads((dest / "generation-trace.json").read_text())
        )
        actions = []
        for act in trace["actions"]:
            groups = defaultdict(list)
            for ptr in act["pointers"]:
                role = selection_role(
                    act["atoms"][0], ptr["role"], ptr["kind"], act["index"]
                )
                if role.unique:
                    groups[role.scope].append(json.dumps(ptr["key"], sort_keys=True))
            # Grammar transitions are checked live by worker.advance/bind/commit.
            actions.append(
                dict(
                    operation=act.get("predicted_feature_type"),
                    pointer_count=len(act["pointers"]),
                    duplicates=sum(len(v) - len(set(v)) for v in groups.values()),
                    committed=act["committed"],
                    commit_attempted=act["commit_attempted"],
                    atoms=act["atoms"],
                    failure=act.get("failure"),
                )
            )
        summary = dict(
            identity=r["identity"],
            prefix_actions=prefix,
            checkpoint_step=step,
            backbone="Qwen2.5-VL-3B",
            full_free_running=True,
            gt_cardinality_used=False,
            termination=trace["termination_reason"],
            failure=trace["failure"],
            actions=actions,
            export=trace["export"],
            trace=str(dest / "generation-trace.json"),
        )
        results.append(summary)
        print(json.dumps(summary), flush=True)
        (a.output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
