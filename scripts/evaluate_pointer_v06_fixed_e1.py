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
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from scripts import train_pointer_v05_scaleup as owner
from scripts.pointer_v05_scaleup_common import MODEL, sha
from scripts.train_pointer_v06_ddp import FORMAT, build_v06_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--evaluation-manifest",
        type=Path,
        help="separate official-Test manifest bound after checkpoint selection",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("fixed_e1", "internal_dev", "official_test"),
        default="fixed_e1",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dev-record-limit", type=int, choices=(128, 512), default=512)
    args = parser.parse_args()
    selection = load_v06_selection(args.selection)
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    metadata = saved.get("metadata", {})
    if (
        saved.get("format") != FORMAT
        or metadata.get("representation") != "pointer/0.3"
        or metadata.get("supervision") != "0.6-causal-generative"
        or metadata.get("grammar_vocabulary_sha256") != V06_GRAMMAR_SHA256
        or metadata.get("index_sha256") != sha(args.selection)
    ):
        raise ValueError("checkpoint and canonical v0.6 selection differ")
    split_fields = {
        "fixed_e1": ("validation", "validation_records"),
        "internal_dev": ("development", "development_records"),
        "official_test": ("test", "test_records"),
    }
    corpus_split, rows_field = split_fields[args.split]
    if args.split == "official_test":
        if args.evaluation_manifest is None:
            parser.error(
                "official Test requires a separate frozen --evaluation-manifest"
            )
        evaluation_manifest = json.loads(args.evaluation_manifest.read_text())
        test_reference_path = args.selection.parent / "test-reference.json"
        if (
            evaluation_manifest.get("schema") != "pointer-v06-final-test-evaluation-v1"
            or evaluation_manifest.get("training_selection_sha256")
            != sha(args.selection)
            or evaluation_manifest.get("test_reference_sha256")
            != sha(test_reference_path)
            or evaluation_manifest.get("checkpoint_sha256") != sha(args.checkpoint)
        ):
            raise ValueError(
                "Test manifest must bind this training selection and the preselected checkpoint"
            )
        rows = evaluation_manifest["records"]
        expected = {
            r["uuid"] for r in json.loads(test_reference_path.read_text())["records"]
        }
        actual = {r["physical_source"]["uuid"] for r in rows}
        if (
            not rows
            or len(actual) != len(rows)
            or not actual <= expected
            or any(r["physical_source"]["split"] != "test" for r in rows)
        ):
            raise ValueError(
                "Test rows do not match the frozen official-Test source reserve"
            )
        train_dev = {
            r["physical_source"]["uuid"]
            for r in selection["records"] + selection.get("development_records", [])
        }
        if actual & train_dev:
            raise ValueError("Test source UUIDs overlap training or Internal Dev")
        selection = {**selection, rows_field: rows}
    else:
        if args.evaluation_manifest is not None:
            parser.error("--evaluation-manifest is only for final official Test")
        rows = selection[rows_field]
        if args.split == "internal_dev":
            rows = rows[: args.dev_record_limit]
            selection = {**selection, rows_field: rows}
    grammar = {token: i for i, token in enumerate(metadata["grammar_classes"])}
    if (
        len(grammar) != 121
        or canonical_digest(metadata["grammar_classes"]) != V06_GRAMMAR_SHA256
    ):
        raise ValueError("checkpoint does not own the 121-label grammar")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = build_v06_model(grammar, device)
    if metadata.get("sketch_version"):
        from models.crs_pointercad.numeric_v2 import (
            enable_numeric_v2,
            NumericFeedbackConfig,
        )

        enable_numeric_v2(model, NumericFeedbackConfig(**metadata["numeric_feedback"]))
    incompatible = model.load_state_dict(saved["model"], strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(
        incompatible.missing_keys
    ):
        raise ValueError("checkpoint trainable model tensors differ")
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor,
        grammar_vocabulary=grammar,
        stage2_conditioning="multiview_vlm",
        sketch_version=metadata.get("sketch_version"),
    )
    corpus = CertifiedPointerV06Corpus(selection, split=corpus_split)
    try:
        identities = {tuple(row["identity"]) for row in rows}
        examples = (
            [
                (key, boundary["action_index"])
                for key in sorted(identities)
                for boundary in corpus.records[key].supervision["command"][
                    "action_boundaries"
                ]
            ]
            if args.split == "official_test"
            else owner.fixed_examples(corpus, identities)
        )
        evaluation = owner.evaluate(
            model, corpus, collator, examples, bn_batch_stats=True
        )
    finally:
        corpus.close()
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": saved["global_step"],
        "selection_sha256": sha(args.selection),
        "representation": "pointer/0.3",
        "supervision": "0.6-causal-generative",
        "evaluation_split": args.split,
        {
            "fixed_e1": "fixed_physical_e1_records",
            "internal_dev": "internal_dev_records",
            "official_test": "official_test_records",
        }[args.split]: len(rows),
        "action_policy": "all supervised Actions"
        if args.split == "official_test"
        else "existing fixed_examples",
        "target_definition": "v0.6 typed grammar and final Body ordinal; teacher forced",
        "evaluation": evaluation,
    }
    if args.split == "official_test":
        report["reserved_test_records"] = evaluation_manifest["reserved_count"]
        report["unavailable_source_records"] = evaluation_manifest[
            "unavailable_source_records"
        ]
        report["evaluation_manifest_sha256"] = sha(args.evaluation_manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "report": str(args.report),
                "global_step": saved["global_step"],
                "actions": evaluation["actions"],
                "grammar_accuracy": evaluation["grammar_accuracy"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
