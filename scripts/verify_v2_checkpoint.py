#!/usr/bin/env python3
"""Reload a trained provisional checkpoint and compare deterministic forced-prefix logits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoProcessor
from models.crs_pointercad import CRSExpandedPointerCAD, PreparedStage2Corpus, Stage2QwenCollator
from scripts.train_provisional_v2_vlm import identity_metadata, load_rows


def main():
    p = argparse.ArgumentParser()
    for name in ("corpus", "provisional", "image-index", "arrow-root", "model", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    value = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = value["metadata"]
    args.accumulation, args.seed, args.lr = meta["accumulation"], meta["seed"], meta["lr"]
    grammar = {atom: index for index, atom in enumerate(meta["grammar_classes"])}
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    manifest, rows = load_rows(args.corpus, args.provisional)
    key = tuple(manifest["entries"][0]["identity"])
    corpus = PreparedStage2Corpus(args.corpus, args.provisional, arrow_image_index=args.image_index,
                                  arrow_dataset_root=args.arrow_root, native_backend="v2")
    record = {**rows[key], "images": corpus.images.images_for(key)}
    sequence = Stage2QwenCollator(processor, grammar_vocabulary=grammar)(record)
    action = sequence.action_boundaries[0]
    state, brep = corpus.state_for(key, action.action_index)
    prefix = sequence.input_ids[:sequence.conditioning_end]
    ids = torch.cat((prefix, sequence.input_ids[action.start:action.end])).unsqueeze(0).cuda()
    mask = torch.ones_like(ids)
    outputs = []
    for _ in range(2):
        model = CRSExpandedPointerCAD(qwen_model=str(args.model), dtype="bf16", use_lora=True,
                                      lora_rank=8, hidden_dim=2048, pointer_dim=128,
                                      grammar_vocab_size=len(grammar), registry_context_mode="TYPE_POOLED",
                                      use_native_brep=True).cuda()
        current = identity_metadata(args, grammar, model)
        current["world_size"] = meta["world_size"]
        current["accumulation"] = meta["accumulation"]
        current["seed"] = meta["seed"]
        current["lr"] = meta["lr"]
        if current != meta:
            raise ValueError("checkpoint identity mismatch")
        incompatible = model.load_state_dict(value["model"], strict=False)
        if incompatible.unexpected_keys or set(meta["trainable_shapes"]) & set(incompatible.missing_keys):
            raise ValueError("checkpoint trainable weight mismatch")
        model.eval()
        with torch.no_grad():
            result = model.forward_ragged(input_ids=ids, attention_mask=mask, states=[state], pointer_specs=[[]],
                breps=[brep], pixel_values=sequence.pixel_values, image_grid_thw=sequence.image_grid_thw,
                context_positions=[sequence.context_position], visual_token_positions=[sequence.visual_token_positions])
            outputs.append(result.grammar_logits.detach().float().cpu())
        del result, model
        torch.cuda.empty_cache()
    delta = float((outputs[0] - outputs[1]).abs().max())
    if delta > 1e-4:
        raise ValueError(f"forced-prefix grammar logits differ by {delta}")
    print(json.dumps({"status": "PASS", "global_step": value["global_step"], "max_logit_delta": delta,
                      "tolerance": 1e-4, "forced_prefix_tokens": ids.shape[1]}))


if __name__ == "__main__":
    main()
