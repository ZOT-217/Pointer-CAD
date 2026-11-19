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
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.inference_v06 import (
    CadWorkerClient,
    InferenceTelemetry,
    ModelPredictorV06,
)
from models.crs_pointercad.training_v05 import text_logits
from scripts.benchmark_pointer_v06_freegen import (
    DEFAULT_B3,
    DEFAULT_CAD_PYTHON,
    DEFAULT_CHECKPOINT,
    SAMPLE_20329,
    _gpu_metadata,
    _load,
    _sample_alarm,
)

PARITY_SUFFIX = (
    "<ss>",
    "BODY",
    "FACE",
    "<face_ptr>",
    "<frame>",
    "<pt>",
    "0",
    "0",
    "0",
    "<dir>",
    "1",
    "0",
    "0",
    "<dir>",
    "0",
    "1",
    "0",
    "<dir>",
    "0",
    "0",
    "1",
    "<sp>",
    "<sl>",
    "<or>",
    "CounterclockwiseLoopOrientation",
    "<sx>",
    "<line>",
    "<lv>",
    "0",
    "<lv>",
    "0",
    "<lv>",
    "0.01",
    "<lv>",
    "0",
)


def prescribed_suffix(max_suffix_atoms=None):
    if max_suffix_atoms is not None and max_suffix_atoms < 5:
        raise ValueError(
            "a bounded parity suffix must include at least one post-Pointer atom"
        )
    return (
        PARITY_SUFFIX if max_suffix_atoms is None else PARITY_SUFFIX[:max_suffix_atoms]
    )


def compare_tensor(actual, reference, *, atol, rtol):
    actual, reference = actual.float(), reference.float()
    difference = actual - reference
    return {
        "allclose": bool(torch.allclose(actual, reference, atol=atol, rtol=rtol)),
        "max_abs_error": float(difference.abs().max()),
        "relative_l2_error": float(
            difference.norm() / reference.norm().clamp_min(1e-12)
        ),
        "argmax_equal": bool(actual.argmax() == reference.argmax()),
    }


def configure_decoder_numerics(model, mode):
    """A diagnostic control only; never used by the generation CLI.

    Keep the loaded weights, LoRA modules, vision tower and CAD conditioning.
    FP32 plus the installed Qwen eager attention isolates low precision/kernel
    effects without replacing the decoder, MRoPE or cache implementation.
    """
    if mode in {"fp32-eager", "bf16-eager"}:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VLAttention,
        )

        decoder = model.base_model.model
        decoder = getattr(decoder, "language_model", decoder)
        if mode == "fp32-eager":
            torch.backends.cuda.matmul.allow_tf32 = False
            decoder.float()
        elif next(decoder.parameters()).dtype != torch.bfloat16:
            raise ValueError("bf16-eager requires the checkpoint BF16 decoder")
        decoder.config._attn_implementation = decoder._attn_implementation = "eager"
        for layer in decoder.layers:
            layer.self_attn.forward = MethodType(
                Qwen2_5_VLAttention.forward, layer.self_attn
            )
    elif mode == "bf16-flash_attention_2":
        decoder = model.base_model.model
        decoder = getattr(decoder, "language_model", decoder)
        if (
            next(decoder.parameters()).dtype != torch.bfloat16
            or decoder.config._attn_implementation != "flash_attention_2"
        ):
            raise ValueError(
                "bf16-flash_attention_2 requires the checkpoint BF16 FlashAttention decoder"
            )
    elif mode != "checkpoint":
        raise ValueError(mode)


class CacheInputAudit:
    """Capture actual Qwen inputs in this fixed-prefix test, with no extra forward."""

    def __init__(self):
        self.inputs = {}
        self.extensions = {}

    def hidden(self, predictor, *, atol, rtol):
        name = "cached" if predictor.use_cache else "uncached"
        original = predictor.model._backbone_forward

        def forward(embeddings, mask, positions, **kwargs):
            previous = self.inputs.get(name)
            start = predictor._cache_length if predictor.use_cache else 0
            past = kwargs.get("past_key_values")
            valid_offsets = not predictor.use_cache or (
                torch.equal(
                    kwargs["cache_position"],
                    torch.arange(
                        start, start + embeddings.shape[1], device=embeddings.device
                    ),
                )
                and (past.get_seq_length() if past is not None else 0) == start
            )
            output = original(embeddings, mask, positions, **kwargs)
            full_embeddings, full_positions = embeddings.detach(), positions
            if start:
                full_embeddings = torch.cat(
                    (previous["embeddings"], full_embeddings), dim=1
                )
                if positions is not None:
                    full_positions = torch.cat(
                        (previous["positions"], positions), dim=-1
                    )
                valid_offsets = (
                    valid_offsets and previous["embeddings"].shape[1] == start
                )
            current = {
                "embeddings": full_embeddings,
                "positions": full_positions,
                "mask": mask,
                "offsets_valid": bool(valid_offsets),
                "cache_start": start,
                "new_positions": embeddings.shape[1],
                "last_hidden": output.last_hidden_state[0, -1].detach(),
            }
            self.extensions[name] = None
            if not predictor.use_cache and previous is not None:
                size = previous["embeddings"].shape[1]
                if size < full_embeddings.shape[1]:
                    positions_equal = (
                        positions is None
                        if previous["positions"] is None
                        else torch.equal(positions[..., :size], previous["positions"])
                    )
                    self.extensions[name] = {
                        "previous_positions": size,
                        "previous_inputs_unchanged": bool(
                            positions_equal
                            and torch.equal(
                                full_embeddings[:, :size], previous["embeddings"]
                            )
                        ),
                        "previous_terminal_hidden": compare_tensor(
                            output.last_hidden_state[0, size - 1],
                            previous["last_hidden"],
                            atol=atol,
                            rtol=rtol,
                        ),
                    }
            self.inputs[name] = current
            return output

        predictor.model._backbone_forward = forward
        try:
            return predictor._hidden()
        finally:
            predictor.model._backbone_forward = original

    def compare(self, reference, cached):
        left, right = self.inputs["uncached"], self.inputs["cached"]
        return {
            "qwen_ids_equal": reference._all_ids() == cached._all_ids(),
            "consumed_embeddings_equal": torch.equal(
                left["embeddings"], right["embeddings"]
            ),
            "mrope_positions_equal": (
                right["positions"] is None
                if left["positions"] is None
                else torch.equal(left["positions"], right["positions"])
            ),
            "attention_masks_equal": torch.equal(left["mask"], right["mask"]),
            "cache_offsets_valid": right["offsets_valid"],
        }

    def cache_boundary(self):
        current = self.inputs["cached"]
        return {
            "cache_start": current["cache_start"],
            "new_positions": current["new_positions"],
            "total_positions": current["embeddings"].shape[1],
        }


@torch.no_grad()
def check(model, processor, labels, args, device):
    predictors = [
        ModelPredictorV06(
            model,
            processor,
            labels,
            use_cache=cache,
            telemetry=InferenceTelemetry(device),
        )
        for cache in (False, True)
    ]
    reference, cached = predictors
    images = [
        args.sample_root / f"modalities/images/view_{i:02d}.png" for i in range(8)
    ]
    crs = args.sample_root / "variants/000-v000/representations/crs.json"
    checks = []
    pointer_checks = []
    audit = CacheInputAudit()

    def compare(site):
        hidden = [
            audit.hidden(predictor, atol=args.atol, rtol=args.rtol)
            for predictor in predictors
        ]
        projections = {
            "hidden": hidden,
            "grammar": [
                model.grammar_head(item.to(model.grammar_head.weight.dtype))
                for item in hidden
            ],
            "scalar": [
                model.numeric_heads.scalar(
                    item.to(model.numeric_heads.scalar.weight.dtype)
                )
                for item in hidden
            ],
        }
        for kind, head in model.numeric_heads.records.items():
            projections[kind] = [head(item.to(head.weight.dtype)) for item in hidden]
        projections["text_logits"] = [text_logits(model, item) for item in hidden]
        checks.append(
            {
                "site": site,
                "atoms": len(cached.action_atoms),
                "context_positions": len(cached._all_ids()),
                "feedback_count": len(cached.feedback_events),
                "feedback_has_reached_input": bool(
                    cached.feedback_events
                    and cached.feedback_events[-1][0] < len(cached._all_ids())
                ),
                "input_contract": audit.compare(reference, cached),
                "cache_boundary": audit.cache_boundary(),
                "uncached_prefix_extension": audit.extensions.get("uncached"),
                "outputs": {
                    kind: compare_tensor(
                        rows[1], rows[0], atol=args.atol, rtol=args.rtol
                    )
                    for kind, rows in projections.items()
                },
            }
        )
        if cached.feedback_events:
            bank = cached.banks["FACE"]
            scores = [
                model.query_heads.score(item, bank, PointerType.FACE) for item in hidden
            ]
            pointer_checks.append(
                {
                    "site": site,
                    **compare_tensor(
                        scores[1], scores[0], atol=args.atol, rtol=args.rtol
                    ),
                }
            )

    with CadWorkerClient(
        cad_python=args.cad_python, b3_source=args.b3_source, grammar_runtime="cached"
    ) as worker:
        worker.request("init", prefix_crs=str(crs), prefix_actions=2)
        opened = worker.request("begin_action")
        reference.prepare(images)
        reference.start_action(opened["snapshot"], opened["summary"])
        # Reuse identical eight-view features and Native/context embeddings in
        # this equivalence check, so only Qwen evaluation strategy differs.
        for name in (
            "prefix_ids",
            "image_grid",
            "visual_positions",
            "context_position",
            "visual_features",
            "state",
            "brep",
            "native_maps",
            "prefix_embeddings",
        ):
            setattr(cached, name, getattr(reference, name))
        cached.banks = {}
        compare("conditioning_prefill")
        response = opened
        suffix = prescribed_suffix(args.max_suffix_atoms)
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
                selected = [
                    predictor.pointer(pending["kind"], pending["role"])
                    for predictor in predictors
                ]
                if selected[0] != selected[1]:
                    raise ValueError(
                        f"cached/uncached pointer selection mismatch: {selected}"
                    )
                response = worker.request("bind", kind=pending["kind"], **selected[0])
                compare("feedback_scheduled_marker_unchanged")
                for predictor in predictors:
                    predictor.forced_atoms(response["forced_atoms"])
        # Exercise a cache rebuild with the identical full causal suffix.
        cached._reset_cache()
        compare("action_cache_rebuild")
    bad_sites = {
        row["site"]
        for row in checks
        if not all(row["input_contract"].values())
        or not all(value["allclose"] for value in row["outputs"].values())
    }
    bad_sites.update(row["site"] for row in pointer_checks if not row["allclose"])
    first_bad = next((row for row in checks if row["site"] in bad_sites), None)
    first_mismatch = (
        {
            "site": first_bad["site"],
            "atoms": first_bad["atoms"],
            "cache_boundary": first_bad["cache_boundary"],
            "feedback_count": first_bad["feedback_count"],
            "feedback_has_reached_input": first_bad["feedback_has_reached_input"],
            "input_contract": first_bad["input_contract"],
            "output_failures": [
                kind
                for kind, value in first_bad["outputs"].items()
                if not value["allclose"]
            ],
            "pointer_score_failure": any(
                row["site"] == first_bad["site"] and not row["allclose"]
                for row in pointer_checks
            ),
        }
        if first_bad
        else None
    )
    return {
        "kind": "prescribed_prefix_equivalence_not_free_generation",
        "checkpoint": str(args.checkpoint),
        "sample_id": "sample-20329",
        "prefix_actions": 2,
        "prescribed_atom_count": len(suffix),
        "gt_future_actions_used": False,
        "gt_pointer_used": False,
        "sidecar_used": False,
        "decoder_numerics": args.decoder_numerics,
        "decoder_dtype": str(next(model.base_model.model.parameters()).dtype),
        "attention_implementation": model.base_model.model.config._attn_implementation,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "vision_dtype": str(next(model.base_model.visual.parameters()).dtype),
        "atol": args.atol,
        "rtol": args.rtol,
        "all_input_contracts_equal": all(
            all(row["input_contract"].values()) for row in checks
        ),
        "all_outputs_within_tolerance": all(
            value["allclose"] for row in checks for value in row["outputs"].values()
        ),
        "grammar_top1_agreement": all(
            row["outputs"]["grammar"]["argmax_equal"] for row in checks
        ),
        "pointer_scores_within_tolerance": bool(pointer_checks)
        and all(row["allclose"] for row in pointer_checks),
        "pointer_top1_agreement": bool(pointer_checks)
        and all(row["argmax_equal"] for row in pointer_checks),
        "first_mismatch": first_mismatch,
        "checks": checks,
        "pointer_checks": pointer_checks,
        "timings": {
            name: predictor.telemetry.as_dict()
            for name, predictor in zip(("uncached", "cached"), predictors)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sample-root", type=Path, default=SAMPLE_20329)
    parser.add_argument("--cad-python", type=Path, default=DEFAULT_CAD_PYTHON)
    parser.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--decoder-numerics",
        choices=("checkpoint", "fp32-eager", "bf16-eager", "bf16-flash_attention_2"),
        default="checkpoint",
        help="fixed-prefix diagnostic control only; does not change generation defaults",
    )
    parser.add_argument(
        "--max-suffix-atoms",
        type=int,
        help="optional prefix of the prescribed test suffix; choose >=5 to include post-Pointer feedback",
    )
    parser.add_argument(
        "--atol", type=float, default=0.02, help="reported BF16 absolute tolerance"
    )
    parser.add_argument(
        "--rtol", type=float, default=0.02, help="reported BF16 relative tolerance"
    )
    args = parser.parse_args()
    if args.max_suffix_atoms is not None and args.max_suffix_atoms < 5:
        parser.error(
            "--max-suffix-atoms must be at least 5 to exercise post-Pointer feedback"
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    try:
        model, labels, processor, step, load_times = _load(args.checkpoint, device)
        configure_decoder_numerics(model, args.decoder_numerics)
        with _sample_alarm(300):
            result = check(model, processor, labels, args, device)
        result.update(
            global_step=step,
            runtime_environment={**_gpu_metadata(device), **load_times},
        )
    except BaseException as exc:
        (args.output_dir / "cache-parity-error.json").write_text(
            json.dumps({"type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n"
        )
        raise
    (args.output_dir / "cache-parity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    passed = all(
        result[key]
        for key in (
            "all_input_contracts_equal",
            "all_outputs_within_tolerance",
            "grammar_top1_agreement",
            "pointer_scores_within_tolerance",
            "pointer_top1_agreement",
        )
    )
    print(
        json.dumps(
            {
                "cache_parity_passed": passed,
                "report": str(args.output_dir / "cache-parity.json"),
            }
        )
    )
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
