#!/usr/bin/env python3
"""Bounded checkpoint probe: real Native/Qwen, frozen GT grammar, predicted pointers.

This is NOT free grammar termination evaluation or a training launcher. Output
logs and a separate micro checkpoint are kept under --output.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

import torch
from transformers import AutoProcessor
from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    _training_action_loss_certified,
)
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.selection import (
    configure_pointer,
    teacher_masks,
    remaining_set_loss,
)
from scripts.train_pointer_v06_ddp import build_v06_model
from scripts.pointer_v05_scaleup_common import MODEL
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


def emit(path, value):
    line = json.dumps(value, allow_nan=False)
    print(line, flush=True)
    with path.open("a") as stream:
        stream.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--decode-limit", type=int, default=8)
    ap.add_argument("--phase", choices=["all", "smoke"], default="all")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "metrics.jsonl"
    random.seed(173)
    torch.manual_seed(173)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < 28 * 2**30:
        raise RuntimeError(
            f"GPU busy: free {free / 2**30:.1f} GiB; wait for Sketch probe"
        )
    emit(
        log,
        dict(
            phase="startup",
            free_gpu_bytes=free,
            total_gpu_bytes=total,
            checkpoint=str(args.checkpoint),
            updates=args.updates,
        ),
    )
    selection = json.loads((args.probe / "selection.json").read_text())
    manifest = json.loads((args.probe / "manifest.json").read_text())
    saved = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=False
    )
    grammar = {s: i for i, s in enumerate(saved["metadata"]["grammar_classes"])}
    model = build_v06_model(grammar, torch.device("cuda"))
    missing = model.load_state_dict(saved["model"], strict=False)
    if missing.unexpected_keys or set(saved["metadata"]["trainable_shapes"]) & set(
        missing.missing_keys
    ):
        raise RuntimeError(str(missing))
    # Adam only creates state for parameters with gradients. Check prior GNN use.
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    ids = saved["optimizer"]["param_groups"][0]["params"]
    graph_states = {
        n: int(saved["optimizer"]["state"].get(i, {}).get("step", 0))
        for n, i in zip(names, ids)
        if "brep.graph_encoder." in n
    }
    emit(
        log,
        dict(
            phase="checkpoint",
            step=saved["global_step"],
            gnn_optimizer_steps=graph_states,
        ),
    )
    del saved
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    corpora = {
        k: CertifiedPointerV06Corpus(
            selection, split="train" if k == "train" else "development"
        )
        for k in ("train", "heldout")
    }
    cache = {}
    sequence_cache = {}

    def item(split, row):
        key = tuple(row["identity"])
        tag = (split, key, row["action"])
        if tag in cache:
            return cache[tag]
        corpus = corpora[split]
        if (split, key) not in sequence_cache:
            seq = corpus.collate_record(key, collator)
            with torch.no_grad():
                visual = model.encode_visual(
                    seq.pixel_values, seq.image_grid_thw
                ).detach()
            sequence_cache[split, key] = (seq, visual)
        seq, visual = sequence_cache[split, key]
        state, brep = corpus.state_for(key, row["action"])
        result = (
            seq,
            corpus.records[key].supervision,
            row["action"],
            state,
            brep,
            visual,
        )
        cache[tag] = result
        return result

    def forward(it, details=False):
        return training_action_loss_v06(
            model,
            *it[:5],
            visual_features=it[5],
            return_details=details,
            collect_metrics=False,
        )

    def teacher_eval(split, rows, stage):
        model.eval()
        configure_pointer(model, "P3")
        values = []
        with torch.no_grad(), uvnet_bn_batch_stats(model, True):
            for row in rows:
                it = item(split, row)
                kw = _training_action_loss_certified(
                    model,
                    *it[:5],
                    expected_version=V06,
                    visual_features=it[5],
                    prepare_only=True,
                )
                out = model.forward_ragged(**kw)
                ss = out.pointer_specs_by_example[0]
                banks = out.candidate_banks_by_example[0]
                valid, pos, multi = teacher_masks(
                    ss, banks, no_repeat=True, remaining_set=True
                )
                loss, _ = remaining_set_loss(out.pointer_logits, pos, valid, multi)
                hits = sum(
                    bool(p[int(x.argmax())]) for x, p in zip(out.pointer_logits, pos)
                )
                strict = sum(
                    int(x.argmax()) == s["target_index"]
                    for x, s in zip(out.pointer_logits, ss)
                )
                values.append(
                    dict(
                        **row,
                        loss=float(loss),
                        remaining_hit=hits / len(ss),
                        strict_hit=strict / len(ss),
                    )
                )
        emit(log, dict(phase="teacher_eval", stage=stage, split=split, rows=values))
        return values

    def decode(rows, stage, modes):
        model.eval()
        results = []
        for split, row in rows:
            it = item(split, row)
            kw = _training_action_loss_certified(
                model,
                *it[:5],
                expected_version=V06,
                visual_features=it[5],
                prepare_only=True,
            )
            ss = kw["pointer_specs"][0]
            for mode in modes:
                configure_pointer(model, mode)
                with torch.no_grad(), uvnet_bn_batch_stats(model, True):
                    choices = model.inference_pointer_decode(
                        kw["input_ids"],
                        kw["attention_mask"],
                        it[3],
                        [s["position"] for s in ss],
                        [s["pointer_type"] for s in ss],
                        breps=[it[4]],
                        feedback_positions=[s["feedback_position"] for s in ss],
                        selection_roles=[s["selection_role"] for s in ss],
                        use_cache=True,
                        image_grid_thw=kw["image_grid_thw"],
                        visual_token_positions=kw["visual_token_positions"][0],
                        context_position=kw["context_positions"][0],
                        visual_features=it[5],
                    )
                groups = defaultdict(list)
                for s, c in zip(ss, choices):
                    groups[s["selection_role"].scope].append((s["target_index"], c[1]))
                for scope, pairs in groups.items():
                    gt = {g for g, p in pairs}
                    pred = {p for g, p in pairs}
                    inter = len(gt & pred)
                    results.append(
                        dict(
                            stage=stage,
                            split=split,
                            identity=row["identity"],
                            action=row["action"],
                            mode=mode,
                            role=scope,
                            bank=row["bank"],
                            slots=len(pairs),
                            unique=len(pred),
                            duplicates=len(pairs) - len(pred),
                            precision=inter / len(pred),
                            recall=inter / len(gt),
                            exact=gt == pred,
                            invalid=0,
                            strict_hit=sum(g == p for g, p in pairs) / len(pairs),
                        )
                    )
                emit(
                    log,
                    dict(
                        phase="decode_action",
                        stage=stage,
                        split=split,
                        action=row["action"],
                        identity=row["identity"],
                        mode=mode,
                        results=results[-len(groups) :],
                    ),
                )
        return results

    try:
        # At most four gradient minibatches, each starts from identical weights.
        smoke_row = next(
            r for r in manifest["train"] if r["bucket"].startswith("medium")
        )
        it = item("train", smoke_row)
        initial_buffers = {n: b.clone() for n, b in model.named_buffers()}
        for mode, gnn in [("P0", False), ("P2", False), ("P3", False), ("P3", True)]:
            model.train()
            configure_pointer(model, mode)
            model.gnn_candidate_context = gnn
            model.zero_grad(set_to_none=True)
            for n, b in model.named_buffers():
                b.copy_(initial_buffers[n])
            torch.manual_seed(173)
            started = time.perf_counter()
            _, metrics = forward(it)
            loss = metrics["pointer"]
            loss.backward()
            groups = {}
            for group, prefix in [
                ("pointer", "query_heads."),
                ("native", "brep.curv_encoder."),
                ("gnn", "brep.graph_encoder."),
                ("lora", "base_model.model."),
                ("owner", "edge_owner_context."),
            ]:
                grads = [
                    p.grad.detach().float()
                    for n, p in model.named_parameters()
                    if n.startswith(prefix) and p.grad is not None
                ]
                groups[group] = dict(
                    tensors=len(grads),
                    norm=sum(float(g.square().sum()) for g in grads) ** 0.5,
                    finite=all(bool(torch.isfinite(g).all()) for g in grads),
                )
            emit(
                log,
                dict(
                    phase="gradient",
                    mode=mode,
                    gnn=gnn,
                    loss=float(loss),
                    groups=groups,
                    seconds=time.perf_counter() - started,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                ),
            )
        for n, b in model.named_buffers():
            b.copy_(initial_buffers[n])
        model.gnn_candidate_context = False
        model.zero_grad(set_to_none=True)
        # Full GT lists selected by category; never truncate their targets/banks.
        decode_rows = []
        for split in ("train", "heldout"):
            seen = set()
            for row in manifest[split]:
                if row["bucket"] not in seen:
                    decode_rows.append((split, row))
                    seen.add(row["bucket"])
        decode_rows = decode_rows[: args.decode_limit]
        before_decode = decode(decode_rows, "before", ["P0", "P1"])
        if args.phase == "smoke":
            return
        before = {
            split: teacher_eval(split, manifest[split], "before")
            for split in ("train", "heldout")
        }
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr
        )
        for step in range(args.updates):
            row = manifest["train"][step % len(manifest["train"])]
            it = item("train", row)
            model.train()
            configure_pointer(model, "P3", random_order=True)
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            _, metrics = forward(it)
            loss = metrics["pointer"]
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("nonfinite pointer loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.query_heads.clamp_parameters()
            emit(
                log,
                dict(
                    phase="optimizer",
                    step=step + 1,
                    loss=float(loss),
                    grad_norm=float(norm),
                    bucket=row["bucket"],
                    seconds=time.perf_counter() - started,
                ),
            )
            if step + 1 in (24, 48):
                teacher_eval("train", manifest["train"][:4], f"step-{step + 1}")
        after = {
            split: teacher_eval(split, manifest[split], "after")
            for split in ("train", "heldout")
        }
        after_decode = decode(decode_rows, "after", ["P3"])
        torch.save(
            {
                "model": {
                    n: t.cpu()
                    for n, t in model.state_dict().items()
                    if not n.startswith("base_model.") or "lora_" in n
                },
                "pointer_selection": {"mode": "P3", "random_order": True},
                "updates": args.updates,
                "source": str(args.checkpoint),
            },
            args.output / "micro.pt",
        )
        result = {
            "before": before,
            "after": after,
            "before_decode": before_decode,
            "after_decode": after_decode,
            "termination": "GT grammar/slot count; predicted selection feedback; no free grammar claim",
        }
        (args.output / "results.json").write_text(json.dumps(result, indent=2))
        emit(log, dict(phase="complete", updates=args.updates))
    finally:
        for corpus in corpora.values():
            corpus.close()


if __name__ == "__main__":
    main()
