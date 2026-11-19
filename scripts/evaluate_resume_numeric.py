"""Fine-grained Degree/Count and numeric validity at an existing checkpoint; no updates."""

import argparse, json, collections, math, gc
from pathlib import Path
from dataclasses import replace
import torch
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.sequence import Stage2QwenCollator
from models.crs_pointercad.training_v05 import training_action_loss_v06
from models.crs_pointercad.numeric_v2 import source_role
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from scripts.validate_unified import apply_role_overrides


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ordinary-only", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    m, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    m.eval()
    processor = load_processor(m.configured_base_model)
    if step == 0:
        apply_role_overrides(
            m,
            dict(
                target_role_scales=dict(knot=10.0, weight=1.0, integer=1.0),
                feedback_role_scales=dict(knot=10.0),
            ),
        )
    C = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort")
    sel = json.load(open(C / "selection.json"))
    man = json.load(open(C / "manifest.json"))
    col = Stage2QwenCollator(
        processor,
        grammar_vocabulary={x: i for i, x in enumerate(labels)},
        stage2_conditioning="multiview_vlm",
        sketch_version=m.sketch_version,
    )
    jobs = []
    if not a.ordinary_only:
        actions = json.load(
            open(
                "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/experiments/numeric-02/actions.json"
            )
        )
        jobs = [dict(**r, split=split) for split, rows in actions.items() for r in rows]
    jobs.extend(
        dict(identity=man["train"][i]["identity"], action=0, split="ordinary-control")
        for i in [0, 1]
    )
    results = []
    for job in jobs:
        key = tuple(job["identity"])
        row = next(r for r in sel["records"] if tuple(r["identity"]) == key)
        corpus = CertifiedPointerV06Corpus(dict(sel, records=[row]), split="train")
        try:
            sup = compile_sketch_v2(corpus.records[key].supervision)
            corpus.records[key] = replace(corpus.records[key], supervision=sup)
            seq = corpus.collate_record(key, col)
            state, brep = corpus.state_for(key, job["action"])
            with torch.no_grad(), uvnet_bn_batch_stats(m, True):
                vis = m.encode_visual(seq.pixel_values, seq.image_grid_thw)
                loss, met, details = training_action_loss_v06(
                    m,
                    seq,
                    sup,
                    job["action"],
                    state,
                    brep,
                    visual_features=vis,
                    return_details=True,
                )
            targets = [
                (seq.scalar_sources[i], float(seq.scalar_targets[i]))
                for i, t in enumerate(seq.scalar_positions)
                if t.action_index == job["action"]
            ]
            values = []
            groups = collections.defaultdict(list)
            for (src, gt), pred in zip(targets, details["scalar"].tolist()):
                role = source_role(src)
                component = (
                    src.get("component") or src.get("json_path", "").split(".")[-1]
                )
                label = (
                    component
                    if role == "integer"
                    else (
                        "radius"
                        if "radius" in src.get("json_path", "")
                        else "coordinates"
                    )
                    if role == "length"
                    else role
                )
                v = dict(
                    path=src.get("json_path"),
                    component=component,
                    role=role,
                    label=label,
                    gt=gt,
                    prediction=pred,
                    error=abs(pred - gt),
                    exact=pred == gt,
                )
                values.append(v)
                groups[label].append(v)
            stats = {
                k: dict(
                    n=len(v),
                    mae=sum(x["error"] for x in v) / len(v),
                    exact=sum(x["exact"] for x in v) / len(v),
                    prediction_min=min(x["prediction"] for x in v),
                    prediction_max=max(x["prediction"] for x in v),
                )
                for k, v in groups.items()
            }
            knots = collections.defaultdict(list)
            for v in values:
                if v["role"] == "knot":
                    knots[v["path"].split(".knots[")[0]].append(v["prediction"])
            result = dict(
                **job,
                checkpoint_step=step,
                loss=float(loss),
                roles=stats,
                values=values,
                knot_curves=len(knots),
                knot_nondecreasing=sum(
                    all(x <= y for x, y in zip(v, v[1:])) for v in knots.values()
                ),
                integer_nonnegative=all(
                    v["prediction"] >= 0 and v["prediction"].is_integer()
                    for v in values
                    if v["role"] == "integer"
                ),
                weights_positive=all(
                    v["prediction"] > 0 for v in values if v["role"] == "weight"
                ),
            )
            results.append(result)
            (a.output / "results.json").write_text(json.dumps(results, indent=2))
            print(
                json.dumps({k: v for k, v in result.items() if k != "values"}),
                flush=True,
            )
        finally:
            corpus.close()


if __name__ == "__main__":
    main()
