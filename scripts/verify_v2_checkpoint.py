#!/usr/bin/env python3
"""Strict provisional checkpoint reload and real eight-view conditioning probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoProcessor

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    PreparedStage2Corpus,
    Stage2QwenCollator,
    training_action_loss,
)
from models.crs_pointercad.action_order import action_order, order_digest
from models.crs_pointercad.brep_bridge import PreparedBRep
from scripts.train_provisional_v2_vlm import (
    identity_metadata,
    load_rows,
    select_eval_actions,
    representative_entries,
    sha,
    evaluate,
)


def max_delta(left, right):
    if isinstance(left, dict):
        return max((max_delta(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, list):
        return max((max_delta(a, b) for a, b in zip(left, right)), default=0.0)
    if left.numel() == 0:
        return 0.0
    return float((left - right).abs().max())


def zero_brep(brep):
    result = PreparedBRep(
        None,
        np.zeros_like(brep.face_features),
        np.zeros_like(brep.edge_features),
        brep.face_keys,
        brep.edge_keys,
        brep.face_adjacency,
        np.zeros_like(brep.loose_edge_features),
        brep.loose_edge_keys,
    )
    object.__setattr__(result, "graph", result.to_dgl())
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "corpus",
        "provisional",
        "image-index",
        "arrow-root",
        "model",
        "checkpoint",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--image-certification",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json",
    )
    parser.add_argument("--heldout-actions", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    value = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (
        value.get("format") != "stage2-vlm-v2-provisional-checkpoint-v1"
        or value["global_step"] < 1
    ):
        raise ValueError("checkpoint is not a completed optimizer step")
    meta = value["metadata"]
    for name in (
        "accumulation",
        "seed",
        "lr",
        "epochs",
        "max_actions",
        "limit_records",
        "workers",
        "checkpoint_every",
        "eval_actions",
        "eval_every",
        "max_steps",
        "max_wall_seconds",
    ):
        setattr(args, name, meta[name])
    manifest, rows = load_rows(args.corpus, args.provisional)
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    train_ids = {tuple(x) for x in split["train"]}
    validation_ids = {tuple(x) for x in split["validation"]}
    entries = [
        entry for entry in manifest["entries"] if tuple(entry["identity"]) in train_ids
    ]
    if args.limit_records:
        entries = representative_entries(entries, rows, args.limit_records)
    train_order = action_order(entries, 0, args.seed)
    if meta["selected_train_sha256"] != order_digest(train_order):
        raise ValueError("selected train identity mismatch")
    heldout = select_eval_actions(manifest, validation_ids, args.eval_actions)
    if meta["heldout_action_sha256"] != order_digest(heldout):
        raise ValueError("heldout action identity mismatch")
    grammar = {atom: index for index, atom in enumerate(meta["grammar_classes"])}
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
    current = identity_metadata(args, grammar, model)
    # Evaluation can run on one GPU; it validates the checkpoint's original
    # training world size without loading or continuing its optimizer.
    current["world_size"] = meta["world_size"]
    current.update(
        selected_train_sha256=meta["selected_train_sha256"],
        heldout_action_sha256=meta["heldout_action_sha256"],
        eval_actions=args.eval_actions,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        max_wall_seconds=args.max_wall_seconds,
        run_data_sha256=sha(args.checkpoint.parent / "run_data.json"),
    )
    if current != meta:
        raise ValueError("checkpoint model, processor, code or data identity mismatch")
    expected = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name in meta["trainable_shapes"] or not name.startswith("base_model.")
    }
    if set(expected) != set(value["model"]) or any(
        expected[name].shape != tensor.shape
        or str(tensor.dtype) != value["saved_model_dtypes"][name]
        for name, tensor in value["model"].items()
    ):
        raise ValueError("checkpoint tensor names, shapes or dtypes mismatch")
    model.load_state_dict(value["model"], strict=False)
    model.eval()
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
    entry, step = next(
        (entry, step)
        for entry in manifest["entries"]
        for step in entry["steps"]
        if step["face_rows"] > 0
        and step["edge_rows"] > 0
        and any(
            target["action_index"] == step["action_index"]
            and target["ref_kind"] in {"FACE", "EDGE"}
            for target in rows[tuple(entry["identity"])]["pointer_targets"]
        )
    )
    key, action = tuple(entry["identity"]), step["action_index"]
    images = corpus.images.images_for(key)
    sequence = collator({**rows[key], "images": images})
    state, brep = corpus.state_for(key, action)
    with torch.no_grad():
        visual = model.encode_visual(sequence.pixel_values, sequence.image_grid_thw)
        _, metrics, reference = training_action_loss(
            model,
            sequence,
            rows[key],
            action,
            state,
            brep,
            visual_features=visual,
            return_details=True,
        )
        swapped = collator({**rows[key], "images": tuple(reversed(images))})
        _, _, changed_image = training_action_loss(
            model, swapped, rows[key], action, state, brep, return_details=True
        )
        _, _, changed_brep = training_action_loss(
            model,
            sequence,
            rows[key],
            action,
            state,
            zero_brep(brep),
            visual_features=visual,
            return_details=True,
        )
        model.grammar_head.weight.add_(0.01)
        model.load_state_dict(value["model"], strict=False)
        _, _, reloaded = training_action_loss(
            model,
            sequence,
            rows[key],
            action,
            state,
            brep,
            visual_features=visual,
            return_details=True,
        )
    head_deltas = {
        name: max_delta(reference[name], reloaded[name])
        for name in ("grammar", "pointer", "scalar", "record")
    }
    if (
        max(head_deltas.values()) > 1e-4
        or reference["candidate_keys"] != reloaded["candidate_keys"]
    ):
        raise ValueError(f"checkpoint reload logit parity failed: {head_deltas}")
    result = {
        "status": "PASS",
        "global_step": value["global_step"],
        "manifest_sha256": meta["v2_manifest_sha256"],
        "split_sha256": meta["split_sha256"],
        "world_size": meta["world_size"],
        "action": [list(key), action],
        "face_rows": len(brep.face_keys),
        "edge_rows": len(brep.edge_keys),
        "image_grid": reference["image_grid"],
        "head_max_delta": head_deltas,
        "tolerance": 1e-4,
        "image_swap_grammar_delta": max_delta(
            reference["grammar"], changed_image["grammar"]
        ),
        "brep_zero_grammar_delta": max_delta(
            reference["grammar"], changed_brep["grammar"]
        ),
        "image_swap_pointer_delta": max_delta(
            reference["pointer"], changed_image["pointer"]
        ),
        "brep_zero_pointer_delta": max_delta(
            reference["pointer"], changed_brep["pointer"]
        ),
        "head_denominators": {
            "grammar": metrics["grammar_stats"]["tokens"],
            "pointer": metrics["pointer_stats"]["slots"],
            "scalar": metrics["scalar_stats"]["components"],
            "record": sum(x["components"] for x in metrics["record_stats"].values()),
        },
    }
    if args.heldout_actions:
        actions = select_eval_actions(manifest, validation_ids, args.heldout_actions)
        result["heldout_probe"] = evaluate(model, corpus, rows, collator, actions)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
