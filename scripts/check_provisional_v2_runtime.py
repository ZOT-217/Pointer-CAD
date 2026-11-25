#!/usr/bin/env python3
"""Cheap runtime checks before reading or hashing the large frozen manifests."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEPENDENCIES = (
    "ijson",
    "numpy",
    "torch",
    "transformers",
    "peft",
    "datasets",
    "pyarrow",
    "PIL",
    "dgl",
    "flash_attn",
)
MODEL_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "chat_template.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)


def check_model_files(model):
    missing = [
        name
        for name in MODEL_FILES
        if not (model / name).is_file() or (model / name).stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(
            f"Incomplete local Qwen model/processor at {model}: {', '.join(missing)}"
        )
    if (
        json.loads((model / "config.json").read_text()).get("model_type")
        != "qwen2_5_vl"
    ):
        raise RuntimeError("Pilot requires the Qwen2.5-VL backbone")


def check_dependencies():
    missing = [name for name in DEPENDENCIES if importlib.util.find_spec(name) is None]
    if missing:
        hint = ""
        if "ijson" in missing:
            wheelhouse = (
                ROOT.parent / "experiment/stageone-vlm-v2-runtime-20261012/wheels"
            )
            offline = (
                f" --no-index --find-links {shlex.quote(str(wheelhouse))}"
                if wheelhouse.is_dir()
                else ""
            )
            hint = (
                "\nInstall the pilot's additional dependency into this exact interpreter:\n"
                f"{shlex.quote(sys.executable)} -m pip install --no-deps -r "
                f"{shlex.quote(str(ROOT / 'scripts/acp/requirements-provisional-v2.txt'))}{offline}"
            )
        raise RuntimeError(
            f"Missing runtime dependencies: {', '.join(missing)}; "
            f"interpreter={sys.executable}" + hint
        )
    # Import as well as find_spec: compiled CUDA/Arrow/DGL extensions may exist
    # on disk but fail to load against the allocation's Python/PyTorch ABI.
    modules = {}
    for name in DEPENDENCIES:
        started = time.perf_counter()
        modules[name] = importlib.import_module(name)
        print(
            json.dumps(
                {
                    "phase": "runtime_import",
                    "module": name,
                    "version": getattr(modules[name], "__version__", None),
                    "seconds": time.perf_counter() - started,
                }
            ),
            flush=True,
        )
    return modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expected-gpus", type=int, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        modules = check_dependencies()
        check_model_files(args.model)
        torch = modules["torch"]
        count = torch.cuda.device_count()
        if count != args.expected_gpus or count < 1:
            raise RuntimeError(
                f"Expected {args.expected_gpus} visible GPUs, found {count}; "
                "run inside the requested ACP GPU allocation"
            )
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from pcad_extended.networks.brep import UVNetEmbedder
        from models.crs_pointercad import CRSExpandedPointerCAD, PreparedStage2Corpus
        from models.crs_pointercad.sequence import Stage2QwenCollator

        processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=True, use_fast=False
        )
        if processor.__class__.__name__ != "Qwen2_5_VLProcessor":
            raise RuntimeError(f"Unexpected processor: {processor.__class__.__name__}")
        # Exercise the same compiled attention extension used by the backbone,
        # and DGL's CUDA graph path on every visible device. No weights/data read.
        for device in range(count):
            with torch.cuda.device(device):
                q = torch.zeros((1, 16, 2, 64), dtype=torch.bfloat16, device="cuda")
                modules["flash_attn"].flash_attn_func(q, q, q, causal=True)
                graph = modules["dgl"].graph(([0], [1])).to(f"cuda:{device}")
                graph.in_degrees()
                torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "phase": "runtime_preflight",
                    "status": "PASS",
                    "python": sys.executable,
                    "visible_gpus": count,
                    "ijson_backend": modules["ijson"].backend,
                    "processor": processor.__class__.__name__,
                    "seconds": time.perf_counter() - started,
                }
            ),
            flush=True,
        )
    except Exception as exc:
        print(
            f"Runtime preflight FAILED before snapshot validation: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
