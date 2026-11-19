#!/usr/bin/env python3
"""Bounded CPU load: one Train, one Dev and one E1; never load model weights."""

import json, os, sys
from pathlib import Path

W = Path(
    os.environ.get(
        "BALANCED_READINESS_ROOT",
        "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k",
    )
)
CODE = W / "assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026"
sys.path.insert(0, str(CODE))
os.environ["B4_V06_MODEL_DIR"] = str(
    W / "assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct"
)
from transformers import AutoProcessor
from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
import scripts.train_pointer_v06_ddp, scripts.benchmark_pointer_v06_batch2_ddp, scripts.evaluate_pointer_v06_fixed_e1

s = load_v06_selection(W / "transfer/derived/selection.json")
processor = AutoProcessor.from_pretrained(
    os.environ["B4_V06_MODEL_DIR"], local_files_only=True, use_fast=False
)
results = []
for split, key in [
    ("train", "records"),
    ("development", "development_records"),
    ("validation", "validation_records"),
]:
    row = s[key][0]
    sample = {**s, key: [row]}
    corpus = CertifiedPointerV06Corpus(sample, split=split)
    grammar = next(iter(corpus.records.values())).supervision["grammar_vocabulary"]
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary={label: i for i, label in enumerate(grammar)}
    )
    seq = corpus.collate_record(tuple(row["identity"]), collator)
    assert (
        len(seq.action_boundaries) == row["actions"]
        and seq.image_grid_thw.shape[0] == 8
    )
    pointer_actions = {
        x["action_index"]
        for x in corpus.records[tuple(row["identity"])].supervision["pointer_targets"]
    }
    if pointer_actions:
        corpus.state_for(tuple(row["identity"]), min(pointer_actions))
    results.append(
        dict(
            split=split,
            actions=row["actions"],
            views=8,
            tokens=int(seq.input_ids.numel()),
        )
    )
    corpus.close()
report = dict(
    cpu_collator_passed=True,
    imports_passed=True,
    processor_loaded=True,
    model_weights_loaded=False,
    gpu_executed=False,
    samples=results,
)
(W / "transfer/cpu-readiness.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
