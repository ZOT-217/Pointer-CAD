#!/usr/bin/env python3
"""Run a trained pointer/0.3 checkpoint against eight images and live CAD."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import signal
import sys
import time

PROCESS_STARTED = time.perf_counter()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoProcessor

from models.crs_pointercad.inference_v06 import (
    GenerationFailure,
    GenerationTimeout,
    InferenceTelemetry,
    ModelPredictorV06,
    continue_from_state,
    image_to_cad,
)
from models.crs_pointercad.native_v05 import V06_GRAMMAR_SHA256, canonical_digest
from scripts.pointer_v05_scaleup_common import MODEL
from scripts.train_pointer_v06_ddp import FORMAT, build_v06_model


DEFAULT_B3 = Path(
    "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021"
)
DEFAULT_CAD_PYTHON = Path("/root/miniconda/envs/cadquery2crs/bin/python")


@contextmanager
def _sample_alarm(seconds: float):
    if seconds <= 0:
        yield
        return
    if not hasattr(signal, "setitimer"):
        raise RuntimeError("sample timeout requires Unix interval timers")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def timed_out(_signum, _frame):
        raise GenerationTimeout(seconds)

    signal.signal(signal.SIGALRM, timed_out)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def load_model(checkpoint: Path, device: torch.device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    from models.crs_pointercad.backbone_qwen35 import CHECKPOINT_FORMAT, load_checkpoint

    if saved.get("format") == CHECKPOINT_FORMAT:
        return load_checkpoint(saved, device)
    metadata = saved.get("metadata", {})
    labels = metadata.get("grammar_classes", ())
    if (
        saved.get("format") != FORMAT
        or metadata.get("representation") != "pointer/0.3"
        or metadata.get("supervision") != "0.6-causal-generative"
        or len(labels) != 121
        or canonical_digest(labels) != V06_GRAMMAR_SHA256
        or metadata.get("grammar_vocabulary_sha256") != V06_GRAMMAR_SHA256
        or not isinstance(metadata.get("trainable_shapes"), dict)
        or int(saved.get("global_step", 0)) < 1
    ):
        raise GenerationFailure(
            "checkpoint",
            "v06_contract",
            "checkpoint is not a trained canonical v0.6 model",
        )
    grammar = {atom: index for index, atom in enumerate(labels)}
    model = build_v06_model(grammar, device)
    if metadata.get("sketch_version"):
        from models.crs_pointercad.sketch_v2 import VERSION
        from models.crs_pointercad.numeric_v2 import (
            enable_numeric_v2,
            NumericFeedbackConfig,
        )

        if (
            metadata["sketch_version"] != VERSION
            or metadata.get("numeric_output_units") != "SI"
        ):
            raise GenerationFailure(
                "checkpoint", "sketch_version", "unsupported Sketch numeric contract"
            )
        enable_numeric_v2(model, NumericFeedbackConfig(**metadata["numeric_feedback"]))
        model.sketch_version = VERSION
    from models.crs_pointercad.selection import configure_pointer

    options = metadata.get("pointer_selection", {})
    configure_pointer(
        model, options.get("mode", "P0"), objective=options.get("objective", "bce")
    )
    model.gnn_candidate_context = options.get("gnn_candidate_context", False)
    model.gnn_context_scale = options.get("gnn_context_scale", 0.1)
    expected = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name in metadata["trainable_shapes"] or not name.startswith("base_model.")
    }
    saved_state = saved.get("model")
    if (
        not isinstance(saved_state, dict)
        or set(saved_state) != set(expected)
        or any(
            saved_state[name].shape != tensor.shape
            or saved_state[name].dtype != tensor.dtype
            for name, tensor in expected.items()
        )
    ):
        raise GenerationFailure(
            "checkpoint",
            "model_weights",
            "checkpoint tensor contract differs from v0.6 model",
        )
    incompatible = model.load_state_dict(saved_state, strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(
        incompatible.missing_keys
    ):
        raise GenerationFailure(
            "checkpoint",
            "model_weights",
            "checkpoint trainable tensors do not match v0.6 model",
        )
    model.eval()
    disable = getattr(model.base_model.model, "gradient_checkpointing_disable", None)
    if callable(disable):
        disable()
    return model, tuple(labels), int(saved["global_step"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for name in ("image_to_cad", "continue_from_state"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument(
            "--images",
            type=Path,
            nargs=8,
            required=True,
            metavar="RGB",
            help="eight ordered canonical target RGB images",
        )
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--pointer-mode", choices=("P0", "P1", "P2", "P3"))
        sub.add_argument("--cad-python", type=Path, default=DEFAULT_CAD_PYTHON)
        sub.add_argument("--b3-source", type=Path, default=DEFAULT_B3)
        sub.add_argument("--max-actions", type=int, default=64)
        sub.add_argument(
            "--max-atoms-per-action",
            type=int,
            default=4096,
            help="per-action Atom bound; 0 disables this external bound",
        )
        sub.add_argument("--max-qwen-tokens", type=int, default=8192)
        sub.add_argument("--qwen-cache", choices=("off", "action"), default="off")
        sub.add_argument(
            "--grammar-runtime",
            choices=("reference", "cached", "sketch-v2"),
            default=None,
        )
        sub.add_argument(
            "--numeric-feedback-format",
            choices=("raw", "sig6", "fixed3"),
            default="raw",
            help="Scalar Head feedback text: raw=training repr(float), sig6=.6g, fixed3=.3f",
        )
        sub.add_argument(
            "--sample-timeout-seconds",
            type=float,
            default=0.0,
            help="request wall-time limit; 0 disables the Python timer",
        )
        sub.add_argument("--diagnose-sketch", action="store_true")
        sub.add_argument(
            "--timing",
            action="store_true",
            help="measure synchronized phase boundaries and Qwen CUDA events",
        )
        if name == "continue_from_state":
            sub.add_argument("--prefix-crs", type=Path, required=True)
            sub.add_argument("--prefix-actions", type=int)
    args = parser.parse_args()
    if (
        args.max_actions < 1
        or args.max_atoms_per_action < 0
        or args.max_qwen_tokens < 1
    ):
        parser.error(
            "max-actions and max-qwen-tokens must be positive; max-atoms-per-action must be nonnegative"
        )
    if args.sample_timeout_seconds < 0 or not torch.isfinite(
        torch.tensor(args.sample_timeout_seconds)
    ):
        parser.error("sample-timeout-seconds must be finite and nonnegative")
    if args.diagnose_sketch and args.max_atoms_per_action > 512:
        parser.error("sketch diagnostics require --max-atoms-per-action <=512")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    telemetry = InferenceTelemetry(device) if args.timing else None
    if telemetry is not None:
        telemetry.synchronize()
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    load_started = time.perf_counter()
    model, labels, step = load_model(args.checkpoint, device)
    if args.pointer_mode is not None:
        from models.crs_pointercad.selection import configure_pointer

        configure_pointer(model, args.pointer_mode)
    if model.qwen35_backbone:
        from models.crs_pointercad.backbone_qwen35 import load_processor

        processor = load_processor(model.configured_base_model)
    else:
        processor = AutoProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False
        )
    if telemetry is not None:
        telemetry.synchronize()
    load_seconds = time.perf_counter() - load_started
    predictor = ModelPredictorV06(
        model,
        processor,
        labels,
        max_qwen_tokens=args.max_qwen_tokens,
        telemetry=telemetry,
        use_cache=args.qwen_cache == "action",
        diagnose_sketch=args.diagnose_sketch,
        numeric_feedback_format=args.numeric_feedback_format,
        sketch_version=getattr(model, "sketch_version", None),
    )
    if args.grammar_runtime is None:
        args.grammar_runtime = (
            "sketch-v2" if getattr(model, "sketch_version", None) else "cached"
        )
    if bool(getattr(model, "sketch_version", None)) != (
        args.grammar_runtime == "sketch-v2"
    ):
        raise ValueError(
            "Sketch-v2 checkpoint and --grammar-runtime sketch-v2 must be selected together"
        )
    arguments = dict(
        predictor=predictor,
        cad_python=args.cad_python,
        b3_source=args.b3_source,
        max_actions=args.max_actions,
        max_atoms_per_action=args.max_atoms_per_action,
        telemetry=telemetry,
        grammar_runtime=args.grammar_runtime,
    )
    warm_started = time.perf_counter()
    with _sample_alarm(args.sample_timeout_seconds):
        if args.mode == "image_to_cad":
            result = image_to_cad(args.images, args.output_dir, **arguments)
        else:
            result = continue_from_state(
                args.images,
                args.prefix_crs,
                args.output_dir,
                prefix_actions=args.prefix_actions,
                **arguments,
            )
    report = {
        **asdict(result),
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": step,
        "qwen_cache": args.qwen_cache,
        "grammar_runtime": args.grammar_runtime,
        "numeric_feedback_format": args.numeric_feedback_format,
        "max_atoms_per_action": args.max_atoms_per_action,
        "sample_timeout_seconds": args.sample_timeout_seconds,
    }
    if telemetry is not None:
        telemetry.synchronize()
        report["runtime"] = {
            "checkpoint_model_processor_load_seconds": load_seconds,
            "warm_generation_seconds": time.perf_counter() - warm_started,
            "cold_end_to_end_seconds": time.perf_counter() - PROCESS_STARTED,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
        }
        (args.output_dir / "inference-result.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    if not result.success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
