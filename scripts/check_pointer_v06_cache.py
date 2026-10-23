#!/usr/bin/env python3
"""Short real-checkpoint cache parity check, NOT a free-generation result.

Uses sample-20329's existing two-action CAD prefix and eight images. The
prescribed legal suffix is synthetic; the FACE selection is model-predicted.
No future GT action, GT pointer or supervision sidecar is opened.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.inference_v06 import CadWorkerClient, InferenceTelemetry, ModelPredictorV06
from models.crs_pointercad.training_v05 import text_logits
from scripts.benchmark_pointer_v06_freegen import (
    DEFAULT_B3, DEFAULT_CAD_PYTHON, DEFAULT_CHECKPOINT, SAMPLE_20329, _gpu_metadata, _load, _sample_alarm,
)


def compare_tensor(actual, reference, *, atol, rtol):
    actual, reference = actual.float(), reference.float()
    difference = actual - reference
    return {"allclose": bool(torch.allclose(actual, reference, atol=atol, rtol=rtol)),
            "max_abs_error": float(difference.abs().max()),
            "relative_l2_error": float(difference.norm() / reference.norm().clamp_min(1e-12)),
            "argmax_equal": bool(actual.argmax() == reference.argmax())}


@torch.no_grad()
def check(model, processor, labels, args, device):
    predictors = [ModelPredictorV06(model, processor, labels, use_cache=cache,
                                   telemetry=InferenceTelemetry(device)) for cache in (False, True)]
    reference, cached = predictors
    images = [args.sample_root / f"modalities/images/view_{i:02d}.png" for i in range(8)]
    crs = args.sample_root / "variants/000-v000/representations/crs.json"
    checks = []
    pointer_checks = []

    def compare(site):
        hidden = [predictor._hidden() for predictor in predictors]
        projections = {"hidden": hidden,
                       "grammar": [model.grammar_head(item.to(model.grammar_head.weight.dtype)) for item in hidden],
                       "scalar": [model.numeric_heads.scalar(item.to(model.numeric_heads.scalar.weight.dtype))
                                  for item in hidden]}
        for kind, head in model.numeric_heads.records.items():
            projections[kind] = [head(item.to(head.weight.dtype)) for item in hidden]
        projections["text_logits"] = [text_logits(model, item) for item in hidden]
        checks.append({"site": site, "atoms": len(cached.action_atoms),
                       "context_positions": len(cached._all_ids()),
                       "feedback_count": len(cached.feedback_events),
                       "feedback_has_reached_input": bool(cached.feedback_events and
                                                          cached.feedback_events[-1][0] < len(cached._all_ids())),
                       "outputs": {kind: compare_tensor(rows[1], rows[0], atol=args.atol, rtol=args.rtol)
                                   for kind, rows in projections.items()}})
        if cached.feedback_events:
            bank = cached.banks["FACE"]
            scores = [model.query_heads.score(item, bank, PointerType.FACE) for item in hidden]
            pointer_checks.append({"site": site,
                                   **compare_tensor(scores[1], scores[0], atol=args.atol, rtol=args.rtol)})

    with CadWorkerClient(cad_python=args.cad_python, b3_source=args.b3_source,
                         grammar_runtime="cached") as worker:
        worker.request("init", prefix_crs=str(crs), prefix_actions=2)
        opened = worker.request("begin_action")
        reference.prepare(images)
        reference.start_action(opened["snapshot"], opened["summary"])
        # Reuse identical eight-view features and Native/context embeddings in
        # this equivalence check, so only Qwen evaluation strategy differs.
        for name in ("prefix_ids", "image_grid", "visual_positions", "context_position", "visual_features",
                     "state", "brep", "native_maps", "prefix_embeddings"):
            setattr(cached, name, getattr(reference, name))
        cached.banks = {}
        compare("conditioning_prefill")
        response = opened
        suffix = ["<ss>", "BODY", "FACE", "<face_ptr>", "<frame>", "<pt>", "0", "0", "0",
                  "<dir>", "1", "0", "0", "<dir>", "0", "1", "0", "<dir>", "0", "0", "1",
                  "<sp>", "<sl>", "<or>", "CounterclockwiseLoopOrientation", "<sx>", "<line>",
                  "<lv>", "0", "<lv>", "0", "<lv>", "0.01", "<lv>", "0"]
        for atom in suffix:
            decision = response["decision"]
            if decision["category"] == "grammar" and atom not in decision["choices"]:
                raise ValueError(f"parity suffix is not legal at {atom}: {decision}")
            for predictor in predictors:
                predictor._append_atom(atom)
            response = worker.request("advance", atom=atom)
            compare("after_" + atom)
            pending = response.get("decision")
            if pending and pending["category"] == "pointer":
                selected = [predictor.pointer(pending["kind"], pending["role"]) for predictor in predictors]
                if selected[0] != selected[1]:
                    raise ValueError(f"cached/uncached pointer selection mismatch: {selected}")
                response = worker.request("bind", kind=pending["kind"], **selected[0])
                compare("feedback_scheduled_marker_unchanged")
                for predictor in predictors:
                    predictor.forced_atoms(response["forced_atoms"])
        # Exercise a cache rebuild with the identical full causal suffix.
        cached._reset_cache()
        compare("action_cache_rebuild")
    return {"kind": "prescribed_prefix_equivalence_not_free_generation", "checkpoint": str(args.checkpoint),
            "sample_id": "sample-20329", "prefix_actions": 2, "prescribed_atom_count": len(suffix),
            "gt_future_actions_used": False, "gt_pointer_used": False, "sidecar_used": False,
            "atol": args.atol, "rtol": args.rtol,
            "all_outputs_within_tolerance": all(value["allclose"] for row in checks for value in row["outputs"].values()),
            "grammar_top1_agreement": all(row["outputs"]["grammar"]["argmax_equal"] for row in checks),
            "pointer_scores_within_tolerance": bool(pointer_checks) and all(row["allclose"] for row in pointer_checks),
            "pointer_top1_agreement": bool(pointer_checks) and all(row["argmax_equal"] for row in pointer_checks),
            "checks": checks, "pointer_checks": pointer_checks,
            "timings": {name: predictor.telemetry.as_dict()
                        for name, predictor in zip(("uncached", "cached"), predictors)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sample-root", type=Path, default=SAMPLE_20329)
    parser.add_argument("--cad-python", type=Path, default=DEFAULT_CAD_PYTHON)
    parser.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--atol", type=float, default=0.02, help="reported BF16 absolute tolerance")
    parser.add_argument("--rtol", type=float, default=0.02, help="reported BF16 relative tolerance")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    try:
        model, labels, processor, step, load_times = _load(args.checkpoint, device)
        with _sample_alarm(300):
            result = check(model, processor, labels, args, device)
        result.update(global_step=step, runtime_environment={**_gpu_metadata(device), **load_times})
    except BaseException as exc:
        (args.output_dir / "cache-parity-error.json").write_text(
            json.dumps({"type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
        raise
    (args.output_dir / "cache-parity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    passed = all(result[key] for key in ("all_outputs_within_tolerance", "grammar_top1_agreement",
                                        "pointer_scores_within_tolerance", "pointer_top1_agreement"))
    print(json.dumps({"cache_parity_passed": passed, "report": str(args.output_dir / "cache-parity.json")}))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
