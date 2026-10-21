#!/usr/bin/env python3
"""Teacher-forced fixed E1 evaluation for a canonical B3 v0.6 checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoProcessor

from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v05 import V06_GRAMMAR_SHA256, canonical_digest
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus, load_v06_selection
from scripts import train_pointer_v05_scaleup as owner
from scripts.pointer_v05_scaleup_common import MODEL, sha
from scripts.train_pointer_v06_ddp import FORMAT, build_v06_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    selection = load_v06_selection(args.selection)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    metadata = saved.get("metadata", {})
    if (saved.get("format") != FORMAT or metadata.get("representation") != "pointer/0.3"
            or metadata.get("supervision") != "0.6-causal-generative"
            or metadata.get("grammar_vocabulary_sha256") != V06_GRAMMAR_SHA256
            or metadata.get("index_sha256") != sha(args.selection)):
        raise ValueError("checkpoint and canonical v0.6 selection differ")
    grammar = {token: i for i, token in enumerate(metadata["grammar_classes"])}
    if len(grammar) != 121 or canonical_digest(metadata["grammar_classes"]) != V06_GRAMMAR_SHA256:
        raise ValueError("checkpoint does not own the 121-label grammar")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = build_v06_model(grammar, device)
    incompatible = model.load_state_dict(saved["model"], strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(incompatible.missing_keys):
        raise ValueError("checkpoint trainable model tensors differ")
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    collator = Stage2QwenCollator(processor, grammar_vocabulary=grammar,
                                  stage2_conditioning="multiview_vlm")
    corpus = CertifiedPointerV06Corpus(selection, split="validation")
    try:
        identities = {tuple(row["identity"]) for row in selection["validation_records"]}
        examples = owner.fixed_examples(corpus, identities)
        evaluation = owner.evaluate(model, corpus, collator, examples, bn_batch_stats=True)
    finally:
        corpus.close()
    report = {"checkpoint": str(args.checkpoint.resolve()), "global_step": saved["global_step"],
              "representation": "pointer/0.3", "supervision": "0.6-causal-generative",
              "fixed_physical_e1_records": len(selection["validation_records"]),
              "target_definition": "v0.6 typed grammar and final Body ordinal; teacher forced",
              "evaluation": evaluation}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"report": str(args.report), "global_step": saved["global_step"],
                      "actions": evaluation["actions"], "grammar_accuracy": evaluation["grammar_accuracy"]},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
