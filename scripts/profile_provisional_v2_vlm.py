#!/usr/bin/env python3
"""Bounded CCI Native V2 action-unit forward/backward profile; no checkpoint claim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoProcessor

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    PreparedStage2Corpus,
    Stage2QwenCollator,
    frozen_grammar_vocabulary,
    training_action_loss,
)
from scripts.train_provisional_v2_vlm import load_rows, process_rss_bytes, sha


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "corpus",
        "provisional",
        "image-index",
        "arrow-root",
        "model",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sample-id")
    parser.add_argument("--action-index", type=int)
    args = parser.parse_args()
    torch.manual_seed(20261012)
    manifest, rows = load_rows(args.corpus, args.provisional)
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    grammar = frozen_grammar_vocabulary(
        rows[tuple(key)] for key in sorted(split["train"])
    )
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    corpus = PreparedStage2Corpus(
        args.corpus,
        args.provisional,
        arrow_image_index=args.image_index,
        arrow_dataset_root=args.arrow_root,
        native_backend="v2",
    )
    model = CRSExpandedPointerCAD(
        qwen_model=str(args.model),
        dtype="bf16",
        use_lora=True,
        lora_rank=8,
        hidden_dim=2048,
        pointer_dim=128,
        grammar_vocab_size=len(grammar),
        registry_context_mode="TYPE_POOLED",
        use_native_brep=True,
    ).cuda()
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    train = {tuple(key) for key in split["train"]}
    candidates = []
    for entry in manifest["entries"]:
        key = tuple(entry["identity"])
        if key not in train:
            continue
        for step in entry["steps"]:
            if step["face_rows"] > 256 or step["edge_rows"] > 512:
                continue
            kinds = {
                bank["kind"]
                for bank in entry.get("model_candidate_banks", ())
                if bank["action_index"] == step["action_index"]
            }
            candidates.append((key, step, kinds))
    selected = []
    if args.sample_id is not None:
        entry = next(
            entry
            for entry in manifest["entries"]
            if entry["identity"][1] == args.sample_id
        )
        step = next(
            step for step in entry["steps"] if step["action_index"] == args.action_index
        )
        key = tuple(entry["identity"])
        kinds = {
            bank["kind"]
            for bank in entry["model_candidate_banks"]
            if bank["action_index"] == args.action_index
        }
        selected = [(key, step, kinds)]
    else:
        selected = default_selection(candidates)
    results = []
    for key, step, kinds in selected:
        action = step["action_index"]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        sequence = collator({**rows[key], "images": corpus.images.images_for(key)})
        state, brep = corpus.state_for(key, action)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics, details = training_action_loss(
            model, sequence, rows[key], action, state, brep, return_details=True
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        results.append(
            {
                "identity": key,
                "action_index": action,
                "operation": rows.operations[key][action],
                "face_rows": step["face_rows"],
                "edge_rows": step["edge_rows"],
                "pointer_kinds": sorted(kinds),
                "action_tokens": details["action_tokens"],
                "grammar_targets": metrics["grammar_stats"]["tokens"],
                "pointer_targets": metrics["pointer_stats"]["slots"],
                "scalar_targets": metrics["scalar_stats"]["components"],
                "record_targets": sum(
                    x["components"] for x in metrics["record_stats"].values()
                ),
                "loss": float(loss.detach()),
                "seconds": elapsed,
                "action_examples_per_second": 1 / elapsed,
                "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
                "peak_host_rss_bytes": process_rss_bytes(),
                "owner_cache_bytes": corpus._record_cache.owner_bytes,
                "owner_cache_hits": corpus._record_cache.hits,
                "owner_cache_misses": corpus._record_cache.misses,
                "owner_cache_evictions": corpus._record_cache.evictions,
                "record_cache": corpus.cache_stats,
            }
        )
        print(json.dumps(results[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "format": "stage2-vlm-v2-cci-profile-v1",
                "status": "PASS",
                "backward_completed": True,
                "manifest_sha256": sha(args.provisional / "provisional_manifest.json"),
                "gpu": torch.cuda.get_device_name(),
                "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
                "results": results,
            },
            stream,
            indent=2,
        )


def default_selection(candidates):
    selected = []
    empty = next(
        item
        for item in candidates
        if item[1]["face_rows"] == 0 and item[1]["edge_rows"] == 0
    )
    selected.append(empty)
    pointer = next(
        item
        for item in candidates
        if item[1]["face_rows"] > 0 and item[2] & {"FACE", "EDGE"}
    )
    selected.append(pointer)
    largest = max(
        (item for item in candidates if item[2] & {"FACE", "EDGE"}),
        key=lambda item: (item[1]["face_rows"], item[1]["edge_rows"]),
    )
    if largest[:2] != pointer[:2]:
        selected.append(largest)
    return selected


if __name__ == "__main__":
    main()
