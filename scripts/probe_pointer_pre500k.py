#!/usr/bin/env python3
"""Controlled Pointer study using Session 1's factory, or old-weight diagnostics.

Factory(args, device) returns model, processor, grammar, metadata in a dict.
Metadata must identify model_family='Qwen3.5-2B', initialization_id, code_commit.
This script does not implement a Qwen3.5 loader or alter the Python environment.
"""

import argparse
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.training_v05 import (
    _training_action_loss_certified,
    training_action_loss_v06,
)
from models.crs_pointercad.selection import (
    configure_pointer,
    teacher_masks,
    remaining_set_loss,
    SelectionState,
)
from models.crs_pointercad.eligibility import operation_local_mask
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats

VARIANTS = {
    "P0": dict(
        mode="P1",
        random_order=False,
        objective="bce",
        gnn=False,
        scale=0.1,
        feedback="raw",
    ),
    "P1": dict(
        mode="P1",
        random_order=False,
        objective="bce",
        gnn=True,
        scale=0.1,
        feedback="graph_enriched",
    ),
    "P2": dict(
        mode="P3",
        random_order=False,
        objective="softmax",
        gnn=True,
        scale=0.1,
        feedback="graph_enriched",
    ),
}
# For non-remaining-set arms, remaining_set_loss uses single-target CE;
# the bce selector is ignored for their non-multi slots.


def setup(model, c):
    configure_pointer(
        model, c["mode"], random_order=c["random_order"], objective=c["objective"]
    )
    model.gnn_candidate_context = c["gnn"]
    model.gnn_context_scale = c["scale"]
    model.gnn_feedback_mode = c.get("feedback", "graph_enriched" if c["gnn"] else "raw")
    if hasattr(model, "unified_config"):
        model.unified_config["pointer"].update(
            no_repeat=model.pointer_no_repeat,
            remaining_set=model.pointer_remaining_set,
            random_order=model.pointer_random_order,
            objective=("remaining_set_" + c["objective"])
            if model.pointer_remaining_set
            else "single_target_ce",
            gnn_candidate_context=model.gnn_candidate_context,
            gnn_context_scale=model.gnn_context_scale,
            gnn_feedback_mode=model.gnn_feedback_mode,
        )


def ranking(scores, positive, valid):
    pos = positive.to(scores.device) & valid.to(scores.device)
    n = int(pos.sum())
    legal = int(valid.sum())
    if not n:
        return dict(
            hit1=None,
            hit5=None,
            recall10=None,
            best_rank=None,
            positives=0,
            valid=legal,
        )
    order = scores.masked_fill(~valid.to(scores.device), -torch.inf).argsort(
        descending=True
    )[:legal]
    hits = pos[order]
    return dict(
        hit1=float(hits[:1].any()),
        hit5=float(hits[:5].any()),
        recall10=float(hits[:10].sum()) / n,
        best_rank=int(hits.nonzero()[0]) + 1,
        positives=n,
        valid=legal,
    )


class Study:
    def __init__(self, args, model, processor, grammar):
        self.args = args
        self.model = model
        self.log = args.output / "metrics.jsonl"
        self.grammar = grammar
        self.collator = Stage2QwenCollator(
            processor,
            grammar_vocabulary=grammar,
            stage2_conditioning="multiview_vlm",
            sketch_version=getattr(model, "sketch_version", None),
        )
        self.selection = json.loads((args.cohort / "selection.json").read_text())
        self.manifest = json.loads((args.cohort / "manifest.json").read_text())
        self.cache = OrderedDict()
        self.rows = {
            tuple(r["identity"]): r
            for f in ["records", "development_records"]
            for r in self.selection[f]
        }

    def emit(self, value):
        line = json.dumps(value, allow_nan=False)
        print(line, flush=True)
        with self.log.open("a") as f:
            f.write(line + "\n")

    def item(self, row):
        key = tuple(row["identity"])
        if key not in self.cache:
            selection = dict(self.selection, records=[self.rows[key]])
            corpus = CertifiedPointerV06Corpus(selection, split="train")
            if getattr(self.model, "sketch_version", None):
                from models.crs_pointercad.sketch_v2 import compile_sketch_v2

                if self.model.sketch_version == "sketch-v2.2":
                    from models.crs_pointercad.sketch_v22 import (
                        compile_sketch_v22 as compile_sketch_v2,
                    )
                from dataclasses import replace

                corpus.records[key] = replace(
                    corpus.records[key],
                    supervision=compile_sketch_v2(corpus.records[key].supervision),
                )
            seq = corpus.collate_record(key, self.collator)
            with torch.no_grad():
                visual = self.model.encode_visual(
                    seq.pixel_values, seq.image_grid_thw
                ).detach()
            self.cache[key] = (corpus, seq, visual)
            if len(self.cache) > 3:
                _, (old, _, _) = self.cache.popitem(last=False)
                old.close()
        self.cache.move_to_end(key)
        corpus, seq, visual = self.cache[key]
        state, brep = corpus.state_for(key, row["action"])
        return seq, corpus.records[key].supervision, row["action"], state, brep, visual

    def kwargs(self, it):
        return _training_action_loss_certified(
            self.model,
            *it[:5],
            expected_version=V06,
            visual_features=it[5],
            prepare_only=True,
        )

    def teacher(self, rows, stage):
        self.model.eval()
        result = []
        with torch.no_grad(), uvnet_bn_batch_stats(self.model, True):
            for row in rows:
                it = self.item(row)
                out = self.model.forward_ragged(**self.kwargs(it))
                ss = out.pointer_specs_by_example[0]
                banks = out.candidate_banks_by_example[0]
                valid, pos, multi = teacher_masks(
                    ss, banks, no_repeat=True, remaining_set=True
                )
                slots = []
                for x, s, b, p, v in zip(out.pointer_logits, ss, banks, pos, valid):
                    slots.append(
                        dict(
                            kind=s["selection_role"].kind,
                            semantics=s["selection_role"].semantics,
                            strict_hit1=int(x.argmax()) == s["target_index"],
                            **ranking(x, p, v),
                        )
                    )
                result.append(dict(**row, metrics=slots))
                self.emit(dict(phase="teacher", stage=stage, **result[-1]))
        return result

    def decode(self, rows, stage, modes=("off", "owner", "active_counterfactual")):
        self.model.eval()
        results = []
        for row in rows:
            try:
                it = self.item(row)
                kw = self.kwargs(it)
                ss = kw["pointer_specs"][0]
                with torch.no_grad(), uvnet_bn_batch_stats(self.model, True):
                    out = self.model.forward_ragged(**kw)
                banks = out.candidate_banks_by_example[0]
                _, gtpos, _ = teacher_masks(
                    ss, banks, no_repeat=True, remaining_set=True
                )
                # Full banks, fresh logits and actual prefix feedback. Fixed grammar
                # and cardinality here; free-running termination is a separate probe.
                for mode in modes:
                    for prefix in ["gt", "predicted"]:
                        if prefix == "gt":
                            prefixstate = SelectionState()
                            logits = []
                            choices = []
                            masks = []
                            for spec, bank, x in zip(ss, banks, out.pointer_logits):
                                role = spec["selection_role"]
                                v = prefixstate.valid_mask(
                                    bank, role
                                ) & operation_local_mask(
                                    bank, role, it[3], prefixstate, mode=mode
                                )
                                y = x.masked_fill(~v.to(x.device), -torch.inf)
                                if not bool(torch.isfinite(y).any()):
                                    raise ValueError("empty eligible GT-prefix bank")
                                logits.append(y)
                                choices.append(
                                    (
                                        spec["pointer_type"],
                                        int(y.argmax()),
                                        bank.index_to_external(int(y.argmax())),
                                    )
                                )
                                masks.append(v)
                                prefixstate.observe(
                                    bank, role, spec["target_index"], enforce=True
                                )
                        else:
                            with (
                                torch.no_grad(),
                                uvnet_bn_batch_stats(self.model, True),
                            ):
                                choices, logits = self.model.inference_pointer_decode(
                                    kw["input_ids"],
                                    kw["attention_mask"],
                                    it[3],
                                    [s["position"] for s in ss],
                                    [s["pointer_type"] for s in ss],
                                    breps=[it[4]],
                                    feedback_positions=[
                                        s["feedback_position"] for s in ss
                                    ],
                                    selection_roles=[s["selection_role"] for s in ss],
                                    use_cache=True,
                                    return_logits=True,
                                    image_grid_thw=kw["image_grid_thw"],
                                    visual_token_positions=kw["visual_token_positions"][
                                        0
                                    ],
                                    context_position=kw["context_positions"][0],
                                    visual_features=it[5],
                                    eligibility_mode=mode,
                                    numeric_feedback=kw.get("numeric_feedback", [()])[
                                        0
                                    ],
                                )
                            masks = [torch.isfinite(x).cpu() for x in logits]
                            initial_valid = masks[0].to(logits[0].device)
                            self.emit(
                                dict(
                                    phase="prefix_parity",
                                    identity=row["identity"],
                                    action=row["action"],
                                    filter=mode,
                                    first_argmax_equal=int(logits[0].argmax())
                                    == int(
                                        out.pointer_logits[0]
                                        .masked_fill(~initial_valid, -torch.inf)
                                        .argmax()
                                    ),
                                    first_logit_max_delta=float(
                                        (
                                            logits[0][initial_valid]
                                            - out.pointer_logits[0][initial_valid]
                                        )
                                        .abs()
                                        .max()
                                    ),
                                )
                            )
                        full = defaultdict(set)
                        pred = defaultdict(set)
                        groups = defaultdict(list)
                        slotmetrics = []
                        for spec, bank in zip(ss, banks):
                            full[spec["selection_role"].scope].add(
                                bank.index_to_external(spec["target_index"])
                            )
                        for j, (spec, bank, x, c, v) in enumerate(
                            zip(ss, banks, logits, choices, masks)
                        ):
                            scope = spec["selection_role"].scope
                            remaining = (
                                gtpos[j]
                                if prefix == "gt"
                                else bank.positive_mask(full[scope] - pred[scope])
                            )
                            slotmetrics.append(
                                dict(
                                    slot=j,
                                    **ranking(x, remaining, v),
                                    strict_hit1=c[1] == spec["target_index"],
                                    owner_hit=getattr(c[2], "owner", None)
                                    == getattr(
                                        bank.index_to_external(spec["target_index"]),
                                        "owner",
                                        None,
                                    ),
                                )
                            )
                            pred[scope].add(c[2])
                            groups[scope].append(c[2])
                        sets = [
                            dict(
                                scope=scope,
                                gt=len(full[scope]),
                                predicted=len(values),
                                unique=len(set(values)),
                                duplicates=len(values) - len(set(values)),
                                recall=len(full[scope] & set(values))
                                / len(full[scope]),
                                precision=len(full[scope] & set(values))
                                / len(set(values)),
                                exact=full[scope] == set(values),
                            )
                            for scope, values in groups.items()
                        ]
                        result = dict(
                            **row,
                            prefix=prefix,
                            filter=mode,
                            sets=sets,
                            slots_metrics=slotmetrics,
                            termination="fixed_GT_grammar_and_count",
                            accuracy_scope="legacy"
                            if self.args.legacy_checkpoint
                            else "Qwen3.5",
                        )
                        results.append(result)
                        self.emit(dict(phase="decode", stage=stage, **result))
                del out, it, kw
            except (RuntimeError, ValueError, MemoryError) as e:
                self.emit(
                    dict(
                        phase="decode_failure",
                        stage=stage,
                        identity=row["identity"],
                        action=row["action"],
                        error=repr(e),
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return results

    def close(self):
        for corpus, _, _ in self.cache.values():
            corpus.close()
        self.cache.clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--factory", help="Session 1 integration module:function")
    p.add_argument("--initialization", type=Path)
    p.add_argument("--legacy-checkpoint", type=Path)
    p.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=["P0", "P1", "P2"]
    )
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--actions-per-update", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stress-only", action="store_true")
    p.add_argument("--stress-samples", nargs="*")
    p.add_argument(
        "--filters",
        nargs="+",
        choices=["off", "owner", "active_counterfactual"],
        default=["off", "owner", "active_counterfactual"],
    )
    p.add_argument("--shared-budget", type=int, default=350)
    p.add_argument("--role-overrides", type=Path)
    a = p.parse_args()
    if a.updates * len(a.variants) > a.shared_budget:
        raise ValueError("requested arms exceed shared update budget")
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / "metrics.jsonl").exists():
        raise ValueError("use a fresh invocation directory; preserve prior evidence")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    if a.shared_budget > 350 or a.shared_budget < 0 or a.updates < 0:
        raise ValueError("shared program budget must be in 0..350")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info()
        if free < 28 * 2**30:
            raise RuntimeError("GPU busy: require 28 GiB free; coordinate with Sketch")
    if a.legacy_checkpoint:
        if a.updates != 0:
            raise ValueError(
                "legacy checkpoint is diagnostic only; Qwen3.5 learning waits for Session 1"
            )
        from scripts.train_pointer_v06_ddp import build_v06_model
        from scripts.pointer_v05_scaleup_common import MODEL
        from transformers import AutoProcessor

        saved = torch.load(
            a.legacy_checkpoint, map_location="cpu", mmap=True, weights_only=False
        )
        grammar = {x: i for i, x in enumerate(saved["metadata"]["grammar_classes"])}
        model = build_v06_model(grammar, device)
        missing = model.load_state_dict(saved["model"], strict=False)
        if missing.unexpected_keys or set(saved["metadata"]["trainable_shapes"]) & set(
            missing.missing_keys
        ):
            raise ValueError(str(missing))
        processor = AutoProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False
        )
        metadata = dict(
            model_family="Qwen2.5-VL-3B",
            checkpoint=str(a.legacy_checkpoint),
            step=saved["global_step"],
        )
        del saved
    else:
        if not a.factory:
            raise ValueError(
                "Qwen3.5 Session 1 factory and unified initialization are required"
            )
        module, function = a.factory.split(":")
        bundle = getattr(importlib.import_module(module), function)(a, device)
        model, processor, grammar, metadata = (
            bundle[k] for k in ["model", "processor", "grammar", "metadata"]
        )
        if metadata.get("model_family") != "Qwen3.5-2B" or not all(
            metadata.get(k) for k in ["initialization_id", "code_commit"]
        ):
            raise ValueError("factory lacks verified unified initialization provenance")
    if a.role_overrides:
        from scripts.validate_unified import apply_role_overrides

        apply_role_overrides(model, json.loads(a.role_overrides.read_text()))
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.native_activation_checkpoint = True
    study = Study(a, model, processor, grammar)
    study.emit(
        dict(
            phase="startup",
            metadata=metadata,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        )
    )
    try:
        stress = study.manifest["stress"]
        if a.stress_samples:
            stress = [r for r in stress if r["identity"][1] in a.stress_samples]
        if a.stress_only or a.legacy_checkpoint:
            setup(model, VARIANTS["P1"])
            r = study.decode(stress, "baseline", modes=a.filters)
            (a.output / "results.json").write_text(json.dumps(r, indent=2))
            return
        train = study.manifest["train"]
        held = study.manifest["heldout"]
        assert not {tuple(r["identity"]) for r in train} & {
            tuple(r["identity"]) for r in held + stress
        }
        # All trainables AND Native BN buffers reset, including previously untrained GNN.
        names = {n for n, p in model.named_parameters() if p.requires_grad} | {
            n for n, b in model.named_buffers()
        }
        initial = {
            n: t.detach().cpu().clone()
            for n, t in model.state_dict().items()
            if n in names
        }
        setup(model, VARIANTS["P0"])
        study.teacher(held, "initial_P0")
        decode_rows = [r for r in held if r["bucket"].startswith(("long", "medium"))][
            :8
        ]
        study.decode(decode_rows, "initial_P0", modes=("off",))
        for variant in a.variants:
            model.load_state_dict(initial, strict=False)
            setup(model, VARIANTS[variant])
            model.pointer_order_generator = torch.Generator().manual_seed(a.seed)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=a.lr
            )
            for step in range(a.updates):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                losses = []
                gnn_before = {
                    n: p.detach().clone()
                    for n, p in model.named_parameters()
                    if n.startswith("brep.graph_encoder.")
                }
                start = time.perf_counter()
                for j in range(a.actions_per_update):
                    index = (step * a.actions_per_update + j) % len(train)
                    torch.manual_seed(a.seed + step * a.actions_per_update + j)
                    random.seed(a.seed + index)
                    np.random.seed(a.seed + index)
                    it = study.item(train[index])
                    _, metrics = training_action_loss_v06(
                        model, *it[:5], visual_features=it[5], collect_metrics=False
                    )
                    loss = metrics["pointer"] / a.actions_per_update
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite pointer objective")
                    loss.backward()
                    losses.append(float(loss.detach()))
                stats = {
                    n: dict(
                        grad_norm=float(p.grad.float().norm())
                        if p.grad is not None
                        else None
                    )
                    for n, p in model.named_parameters()
                    if n in gnn_before
                }
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                model.query_heads.clamp_parameters()
                for n, p in model.named_parameters():
                    if n in stats:
                        stats[n]["update_norm"] = float(
                            (p.detach() - gnn_before[n]).float().norm()
                        )
                        stats[n]["adam_step"] = int(
                            optimizer.state.get(p, {}).get("step", 0)
                        )
                if (step + 1) % 25 == 0:
                    torch.save(
                        dict(
                            model={
                                n: t.detach().cpu()
                                for n, t in model.state_dict().items()
                                if n in names
                            },
                            metadata=metadata,
                            variant=variant,
                            updates=step + 1,
                            optimizer=optimizer.state_dict(),
                        ),
                        a.output / (variant + "-latest.pt"),
                    )
                study.emit(
                    dict(
                        phase="optimizer",
                        variant=variant,
                        step=step + 1,
                        loss=sum(losses),
                        gradient_norm=float(norm),
                        gnn=stats,
                        seconds=time.perf_counter() - start,
                    )
                )
            study.teacher(held, variant)
            study.decode(decode_rows, variant, modes=("off",))
            study.decode(
                sorted(stress, key=lambda r: r["bank"], reverse=True),
                variant,
                modes=("off",),
            )
            from models.crs_pointercad.backbone_qwen35 import checkpoint_payload

            portable = checkpoint_payload(model, list(grammar), global_step=a.updates)
            portable.update(variant=variant, optimizer=optimizer.state_dict())
            torch.save(portable, a.output / (variant + "-portable.pt"))
            torch.save(
                dict(
                    model={
                        n: t.detach().cpu()
                        for n, t in model.state_dict().items()
                        if n in names
                    },
                    metadata=metadata,
                    variant=variant,
                    config=VARIANTS[variant],
                    updates=a.updates,
                    optimizer=optimizer.state_dict(),
                ),
                a.output / (variant + ".pt"),
            )
            del optimizer
        study.emit(
            dict(phase="complete", effective_updates=a.updates * len(a.variants))
        )
    finally:
        study.close()


if __name__ == "__main__":
    main()
