"""Bounded real neural continuations; GT prefix history, no future grammar/cardinality."""

import argparse, json, time, gc
from pathlib import Path
import torch
from models.crs_pointercad.images import Stage2ImageManifest
from models.crs_pointercad.inference_v06 import (
    ModelPredictorV06,
    continue_from_state,
    image_to_cad,
)
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.infer_pointer_v06 import (
    load_model,
    _sample_alarm,
    DEFAULT_B3,
    DEFAULT_CAD_PYTHON,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / "results.json").exists()
    torch.set_num_threads(1)
    m, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    processor = load_processor(m.configured_base_model)
    m.language_model.gradient_checkpointing_disable()
    results = []
    for job in json.load(open(a.jobs)):
        row = job["row"]
        dest = a.output / job["label"]
        images = Stage2ImageManifest(row["image_manifest"]).paths_for(row["identity"])
        predictor = ModelPredictorV06(
            m, processor, labels, max_qwen_tokens=8192, use_cache=False
        )
        start = time.monotonic()
        try:
            with _sample_alarm(a.seconds):
                kwargs = dict(
                    predictor=predictor,
                    cad_python=DEFAULT_CAD_PYTHON,
                    b3_source=DEFAULT_B3,
                    max_actions=1,
                    max_atoms_per_action=256,
                    grammar_runtime="sketch-v2",
                )
                result = (
                    continue_from_state(
                        images, row["crs"], dest, prefix_actions=job["action"], **kwargs
                    )
                    if job["action"]
                    else image_to_cad(images, dest, **kwargs)
                )
            trace = json.load(open(dest / "generation-trace.json"))
            entry = dict(
                identity=row["identity"],
                label=job["label"],
                prefix_actions=job["action"],
                checkpoint=str(a.checkpoint),
                step=step,
                protocol="C: all new grammar/numeric/pointer predicted; history is GT prefix",
                numeric_reference="full_prefix",
                termination=trace["termination_reason"],
                failure=trace["failure"],
                actions=[
                    dict(
                        operation=x.get("predicted_feature_type"),
                        atoms=x["atoms"],
                        committed=x["committed"],
                        pointer_count=len(x["pointers"]),
                        pointers=x["pointers"],
                        decisions=x["decisions"],
                    )
                    for x in trace["actions"]
                ],
                export=trace["export"],
                trace=str(dest / "generation-trace.json"),
                seconds=time.monotonic() - start,
            )
        except Exception as e:
            entry = dict(
                identity=row["identity"],
                label=job["label"],
                error=repr(e),
                seconds=time.monotonic() - start,
            )
        results.append(entry)
        (a.output / "results.json").write_text(json.dumps(results, indent=2))
        print(
            json.dumps({k: v for k, v in entry.items() if k != "actions"}), flush=True
        )
        del predictor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
