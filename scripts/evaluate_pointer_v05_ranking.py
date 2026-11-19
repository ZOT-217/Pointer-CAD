#!/usr/bin/env python3
"""Fixed-set ranking diagnosis on the certified 32-record Pointer v0.5 release."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    CertifiedPointerV05Corpus,
    Stage2QwenCollator,
)
from models.crs_pointercad.native_v05 import file_sha, require
from models.crs_pointercad.training_v05 import (
    training_action_loss_v05,
    action_inputs_v05,
)
from scripts.train_pointer_v05_vlm import CHECKPOINT, CHAMFER_OUTLIER, trainable_digest
import scripts.train_provisional_v2_vlm as legacy

NUMERIC_KEYS = (
    "slots",
    "any_positive_at_1",
    "top3",
    "reciprocal_rank_sum",
    "rank_sum",
    "margin_sum",
    "margin_slots",
    "bce_loss_sum",
    "ce_loss_sum",
    "positive_probability_sum",
)
EDGE_PROBE = (("zero2cad100k-train", "sample-07997", "000", "v000"), 3)


def _add(group, row):
    for key in NUMERIC_KEYS:
        group[key] += row.get(key, 0)


def _final(group):
    n = group["slots"]
    if not n:
        return {"slots": 0}
    return {
        "slots": n,
        "top1": group["any_positive_at_1"],
        "top1_accuracy": group["any_positive_at_1"] / n,
        "top3_accuracy": group["top3"] / n,
        "mrr": group["reciprocal_rank_sum"] / n,
        "mean_rank": group["rank_sum"] / n,
        "mean_positive_hardest_negative_margin": group["margin_sum"]
        / group["margin_slots"]
        if group["margin_slots"]
        else None,
        "margin_slots": group["margin_slots"],
        "mean_bce_per_slot": group["bce_loss_sum"] / n,
        "mean_ce_per_slot": group["ce_loss_sum"] / n,
        "mean_positive_probability": group["positive_probability_sum"] / n,
    }


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(float(x) for x in values)
    at = lambda fraction: ordered[round((len(ordered) - 1) * fraction)]
    return {
        "min": ordered[0],
        "p10": at(0.10),
        "p25": at(0.25),
        "median": at(0.50),
        "p75": at(0.75),
        "p90": at(0.90),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _outlier_details(
    model, details, sources, sequence, action, state, brep, visual, *, perturb
):
    require(
        len(sources) == len(details["pointer"]) == 444,
        "outlier diagnostic lost pointer slots",
    )
    specs = details["pointer_specs"]
    require(
        all(
            a["position"] < a["feedback_position"] <= b["position"]
            for a, b in zip(specs, specs[1:])
        ),
        "outlier pointer feedback overlaps a later prediction site",
    )
    require(
        len({source["target_index"] for source in sources}) == 444
        and all(len(scores) == 456 for scores in details["pointer"]),
        "outlier targets/banks differ",
    )
    feedback = torch.stack(details["feedback_vectors"])
    prefix = torch.cat(
        (feedback.new_zeros((1, feedback.shape[-1])), feedback.cumsum(0)[:-1]), dim=0
    )
    # PointerType enumeration index, not ModuleDict order, owns the typed feedback row.
    from models.crs_pointercad.contracts import PointerType

    type_embedding = (
        model.feedback.type_embeddings.weight[list(PointerType).index(PointerType.EDGE)]
        .detach()
        .float()
        .cpu()
    )
    hidden = torch.stack(details["pointer_hidden"])
    query = (
        model.query_heads.query(
            hidden.to(next(model.query_heads.parameters()).device), PointerType.EDGE
        )
        .detach()
        .float()
        .cpu()
    )
    scores = [s.float() for s in details["pointer"]]
    positive_scores, hardest_negative, mean_negative, probabilities, ranks, bce, ce = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for row, source in zip(scores, sources):
        index = source["target_index"]
        negative = torch.cat((row[:index], row[index + 1 :]))
        positive_scores.append(float(row[index]))
        hardest_negative.append(float(negative.max()))
        mean_negative.append(float(negative.mean()))
        probabilities.append(float(row.softmax(0)[index]))
        ranks.append(int((row.argsort(descending=True) == index).nonzero()[0]) + 1)
        mask = torch.zeros_like(row)
        mask[index] = 1
        bce.append(
            float(F.binary_cross_entropy_with_logits(row, mask, reduction="mean"))
        )
        ce.append(float(F.cross_entropy(row.unsqueeze(0), torch.tensor([index]))))
    margin = [p - n for p, n in zip(positive_scores, hardest_negative)]
    quartiles = []
    for start in range(0, 444, 111):
        end = min(444, start + 111)
        part = ranks[start:end]
        quartiles.append(
            {
                "slots": [start, end - 1],
                "top1": sum(rank == 1 for rank in part),
                "mrr": statistics.fmean(1 / rank for rank in part),
                "mean_margin": statistics.fmean(margin[start:end]),
                "mean_ce": statistics.fmean(ce[start:end]),
                "mean_bce": statistics.fmean(bce[start:end]),
            }
        )
    tau = float(model.query_heads.log_tau["PTR_EDGE"].detach().exp().clamp(max=100))
    result = {
        "identity": CHAMFER_OUTLIER[0],
        "action_index": CHAMFER_OUTLIER[1],
        "operation_branch": "EqualDistanceChamferType",
        "pointer_slots": 444,
        "bank_rows": 456,
        "unique_selected_bank_indices": 444,
        "pointer_positions": [s["position"] for s in specs],
        "feedback_positions": [s["feedback_position"] for s in specs],
        "feedback_precedes_next_prediction": True,
        "base_input_embedding_norm": _quantiles(details["input_embedding_norms"]),
        "feedback_vector_norm": _quantiles(feedback.norm(dim=-1).tolist()),
        "feedback_type_embedding_norm": float(type_embedding.norm()),
        "feedback_selected_projection_norm": _quantiles(
            (feedback - type_embedding).norm(dim=-1).tolist()
        ),
        "accumulated_feedback_norm_before_slot": _quantiles(
            prefix.norm(dim=-1).tolist()
        ),
        "accumulated_to_base_embedding_norm_ratio": _quantiles(
            (
                prefix.norm(dim=-1)
                / torch.tensor(details["input_embedding_norms"]).clamp_min(1e-6)
            ).tolist()
        ),
        "feedback_consecutive_l2": _quantiles(
            (feedback[1:] - feedback[:-1]).norm(dim=-1).tolist()
        ),
        "hidden_consecutive_l2": _quantiles(
            (hidden[1:] - hidden[:-1]).norm(dim=-1).tolist()
        ),
        "hidden_consecutive_cosine": _quantiles(
            F.cosine_similarity(hidden[1:], hidden[:-1], dim=-1).tolist()
        ),
        "query_norm_before_normalization": _quantiles(query.norm(dim=-1).tolist()),
        "typed_temperature": tau,
        "positive_logit": _quantiles(positive_scores),
        "hardest_negative_logit": _quantiles(hardest_negative),
        "mean_negative_logit": _quantiles(mean_negative),
        "margin": _quantiles(margin),
        "positive_softmax_probability": _quantiles(probabilities),
        "rank": _quantiles(ranks),
        "bce_per_slot": _quantiles(bce),
        "ce_per_slot": _quantiles(ce),
        "slot_quartiles": quartiles,
    }
    if perturb:
        ids, mask, _ = action_inputs_v05(
            sequence, action, device=next(model.parameters()).device
        )
        changed = [dict(s) for s in specs]
        changed[0]["target_index"] = (changed[0]["target_index"] + 228) % 456
        require(
            changed[0]["target_index"] != specs[0]["target_index"],
            "feedback perturbation did not change target",
        )
        with torch.no_grad():
            output = model.forward_ragged(
                input_ids=ids,
                attention_mask=mask,
                states=[state],
                pointer_specs=[changed],
                breps=[brep],
                pixel_values=sequence.pixel_values,
                image_grid_thw=sequence.image_grid_thw,
                context_positions=[sequence.context_position],
                visual_token_positions=[sequence.visual_token_positions],
                visual_features=visual,
            )
        changed_scores = output.pointer_logits_by_example[0]
        deltas = [
            float(
                (details["pointer"][i] - changed_scores[i].detach().float().cpu())
                .abs()
                .max()
            )
            for i in (0, 1, 100, 443)
        ]
        result["first_feedback_perturbation"] = {
            "old_index": specs[0]["target_index"],
            "new_index": changed[0]["target_index"],
            "max_score_delta_slots_0_1_100_443": deltas,
            "current_prediction_unchanged": deltas[0] <= 1e-2,
            "later_prediction_changes": max(deltas[1:]) > max(1e-4, deltas[0] * 10),
        }
        require(
            result["first_feedback_perturbation"]["current_prediction_unchanged"]
            and result["first_feedback_perturbation"]["later_prediction_changes"],
            "real Chamfer teacher feedback did not obey the causal boundary",
        )
    return result


def _ordinary_edge_details(
    model, details, sources, sequence, action, state, brep, visual
):
    from models.crs_pointercad.contracts import PointerType

    require(
        len(sources) == len(details["pointer"]) == 24
        and all(source["kind"] == "EDGE" for source in sources)
        and len({source["target_index"] for source in sources}) == 24
        and all(len(scores) == 36 for scores in details["pointer"]),
        "ordinary EDGE probe differs from its certified 24-of-36 bank",
    )
    require(
        all(row == details["candidate_keys"][0] for row in details["candidate_keys"]),
        "ordinary EDGE slots use different candidate banks",
    )
    candidates = details["first_candidate_embeddings"]
    require(
        candidates.shape == (36, model.query_heads.pointer_dim),
        "ordinary EDGE embeddings differ",
    )
    normalized_candidates = F.normalize(candidates, dim=-1)
    pairwise = normalized_candidates @ normalized_candidates.T
    candidate_pairs = pairwise[torch.triu_indices(36, 36, offset=1).unbind(0)]
    hidden = torch.stack(details["pointer_hidden"])
    queries = (
        model.query_heads.query(
            hidden.to(next(model.query_heads.parameters()).device), PointerType.EDGE
        )
        .detach()
        .float()
        .cpu()
    )
    normalized_queries = F.normalize(queries, dim=-1)
    feedback = torch.stack(details["feedback_vectors"])
    prefix = torch.cat(
        (feedback.new_zeros((1, feedback.shape[-1])), feedback.cumsum(0)[:-1]), dim=0
    )
    scores = torch.stack(details["pointer"])
    positives = torch.tensor([source["target_index"] for source in sources])
    positive_scores = scores.gather(1, positives[:, None]).squeeze(1)
    negative_scores = scores.clone()
    negative_scores.scatter_(1, positives[:, None], float("-inf"))
    specs = details["pointer_specs"]
    require(
        all(
            a["position"] < a["feedback_position"] <= b["position"]
            for a, b in zip(specs, specs[1:])
        ),
        "ordinary EDGE feedback overlaps its next prediction",
    )
    changed = [dict(spec) for spec in specs]
    changed[0]["target_index"] = (changed[0]["target_index"] + 12) % 36
    ids, mask, _ = action_inputs_v05(
        sequence, action, device=next(model.parameters()).device
    )
    with torch.no_grad():
        output = model.forward_ragged(
            input_ids=ids,
            attention_mask=mask,
            states=[state],
            pointer_specs=[changed],
            breps=[brep],
            pixel_values=sequence.pixel_values,
            image_grid_thw=sequence.image_grid_thw,
            context_positions=[sequence.context_position],
            visual_token_positions=[sequence.visual_token_positions],
            visual_features=visual,
        )
    deltas = [
        float(
            (
                details["pointer"][i]
                - output.pointer_logits_by_example[0][i].detach().float().cpu()
            )
            .abs()
            .max()
        )
        for i in (0, 1, 23)
    ]
    require(
        deltas[0] <= 1e-2 and max(deltas[1:]) > max(1e-4, deltas[0] * 10),
        "ordinary EDGE teacher feedback did not obey the causal boundary",
    )
    return {
        "identity": EDGE_PROBE[0],
        "action_index": action,
        "pointer_slots": 24,
        "bank_rows": 36,
        "candidate_embedding_norm": _quantiles(candidates.norm(dim=-1).tolist()),
        "candidate_pairwise_cosine": _quantiles(candidate_pairs.tolist()),
        "query_norm": _quantiles(queries.norm(dim=-1).tolist()),
        "query_consecutive_cosine": _quantiles(
            F.cosine_similarity(
                normalized_queries[1:], normalized_queries[:-1], dim=-1
            ).tolist()
        ),
        "query_selected_candidate_cosine": _quantiles(
            (normalized_queries * normalized_candidates[positives]).sum(-1).tolist()
        ),
        "feedback_vector_norm": _quantiles(feedback.norm(dim=-1).tolist()),
        "accumulated_feedback_norm_before_slot": _quantiles(
            prefix.norm(dim=-1).tolist()
        ),
        "marker_input_embedding_norm": _quantiles(details["input_embedding_norms"]),
        "score_standard_deviation_across_bank": _quantiles(scores.std(dim=-1).tolist()),
        "positive_logit": _quantiles(positive_scores.tolist()),
        "hardest_negative_logit": _quantiles(negative_scores.max(-1).values.tolist()),
        "typed_temperature": float(
            model.query_heads.log_tau["PTR_EDGE"].detach().exp().clamp(max=100)
        ),
        "first_feedback_perturbation": {
            "old_index": specs[0]["target_index"],
            "new_index": changed[0]["target_index"],
            "max_score_delta_slots_0_1_23": deltas,
        },
    }


def _load_checkpoint(model, path, release_hash, anchors_hash):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    meta = saved["metadata"]
    require(
        saved["format"] == CHECKPOINT
        and meta["representation"] == "pointer/0.2"
        and meta["supervision"] == "0.5-causal-targets"
        and meta["release_sha256"] == release_hash
        and meta["anchors_sha256"] == anchors_hash
        and meta["base_shards"] == legacy.BASE_SHARDS,
        "fixed-evaluation checkpoint has incompatible certified provenance",
    )
    expected = {
        name
        for name in model.state_dict()
        if name in meta["trainable_shapes"] or not name.startswith("base_model.")
    }
    require(
        set(saved["model"]) == expected,
        "fixed-evaluation checkpoint lacks model parameters or buffers",
    )
    incompatible = model.load_state_dict(saved["model"], strict=False)
    require(
        not incompatible.unexpected_keys
        and not expected.intersection(incompatible.missing_keys),
        "fixed-evaluation checkpoint restoration differs",
    )
    return {
        "global_step": saved["global_step"],
        "epoch": saved["epoch"],
        "checkpoint_trainable_sha256": trainable_digest(model),
        "training_pointer_objective": meta.get("pointer_objective", "bce"),
    }


def _evaluate(model, corpus, collator, only_outlier, perturb, only_edge_probe):
    groups = defaultdict(Counter)
    by_kind, by_kind_no, by_bank, by_bank_no = (
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(Counter),
    )
    by_list, by_large = defaultdict(Counter), defaultdict(Counter)
    accounting, accounting_no = Counter(), Counter()
    channels, grammar = Counter(), Counter()
    actions, outlier, edge_probe = 0, None, None
    with torch.no_grad():
        for key, record in sorted(corpus.records.items()):
            action_ids = [
                a["action_index"]
                for a in record.supervision["command"]["action_boundaries"]
            ]
            if only_outlier:
                action_ids = [
                    action for action in action_ids if (key, action) == CHAMFER_OUTLIER
                ]
            if only_edge_probe:
                action_ids = [
                    action for action in action_ids if (key, action) == EDGE_PROBE
                ]
            if not action_ids:
                continue
            sequence = corpus.collate_record(key, collator)
            visual = model.encode_visual(sequence.pixel_values, sequence.image_grid_thw)
            for action in action_ids:
                state, brep = corpus.state_for(key, action)
                is_outlier = (key, action) == CHAMFER_OUTLIER
                is_edge_probe = only_edge_probe and (key, action) == EDGE_PROBE
                evaluated = training_action_loss_v05(
                    model,
                    sequence,
                    record.supervision,
                    action,
                    state,
                    brep,
                    visual_features=visual,
                    return_details=is_outlier or is_edge_probe,
                )
                if is_outlier or is_edge_probe:
                    loss, metrics, details = evaluated
                else:
                    loss, metrics = evaluated
                require(
                    bool(torch.isfinite(loss)),
                    "fixed evaluation produced a nonfinite loss",
                )
                actions += 1
                accounting.update(metrics["accounting"])
                channels.update(
                    {
                        name: float(metrics[name])
                        for name in ("grammar", "pointer", "scalar", "record", "text")
                    }
                )
                grammar.update(metrics["grammar_stats"])
                pointer = metrics["pointer_stats"]
                _add(groups["all"], pointer)
                if is_outlier:
                    _add(groups["outlier"], pointer)
                    sources = [
                        record.supervision["pointer_targets"][t.source_index]
                        for t in sequence.pointer_positions
                        if t.action_index == action
                    ]
                    outlier = _outlier_details(
                        model,
                        details,
                        sources,
                        sequence,
                        action,
                        state,
                        brep,
                        visual,
                        perturb=perturb,
                    )
                else:
                    _add(groups["without_outlier"], pointer)
                    accounting_no.update(metrics["accounting"])
                if is_edge_probe:
                    sources = [
                        record.supervision["pointer_targets"][t.source_index]
                        for t in sequence.pointer_positions
                        if t.action_index == action
                    ]
                    edge_probe = _ordinary_edge_details(
                        model, details, sources, sequence, action, state, brep, visual
                    )
                for kind, row in pointer["by_type"].items():
                    _add(by_kind[kind], row)
                    if not is_outlier:
                        _add(by_kind_no[kind], row)
                for size, row in pointer["by_bank_size"].items():
                    _add(by_bank[size], row)
                    if not is_outlier:
                        _add(by_bank_no[size], row)
                for size, row in pointer["by_list_size"].items():
                    _add(by_list[size], row)
                for size, row in pointer["by_large_list"].items():
                    _add(by_large[size], row)
                print(
                    json.dumps(
                        {
                            "phase": "fixed_action",
                            "identity": key,
                            "action": action,
                            "pointer_slots": pointer["slots"],
                            "pointer_top1": pointer["any_positive_at_1"],
                            "pointer_mrr": pointer["reciprocal_rank_sum"]
                            / pointer["slots"]
                            if pointer["slots"]
                            else None,
                        }
                    ),
                    flush=True,
                )
    return {
        "actions": actions,
        "accounting": dict(accounting),
        "accounting_without_outlier": dict(accounting_no),
        "grammar_accuracy": grammar["correct"] / grammar["tokens"],
        "mean_channel_loss_per_action": {k: v / actions for k, v in channels.items()},
        "pointer": {
            "all": _final(groups["all"]),
            "without_outlier": _final(groups["without_outlier"]),
            "outlier": _final(groups["outlier"]),
            "by_kind": {k: _final(v) for k, v in sorted(by_kind.items())},
            "by_kind_without_outlier": {
                k: _final(v) for k, v in sorted(by_kind_no.items())
            },
            "by_bank_size": {k: _final(v) for k, v in sorted(by_bank.items())},
            "by_bank_size_without_outlier": {
                k: _final(v) for k, v in sorted(by_bank_no.items())
            },
            "by_list_size": {k: _final(v) for k, v in sorted(by_list.items())},
            "by_large_list": {k: _final(v) for k, v in sorted(by_large.items())},
        },
        "outlier_diagnostic": outlier,
        "ordinary_edge_diagnostic": edge_probe,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "certified-release",
        "corpus-root",
        "anchors",
        "b3-source",
        "verifier-python",
        "image-index",
        "image-certification",
        "arrow-root",
        "model",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--b3-compiler-commit", default="60367adc22017f1e7ea9b07e8690300524322826"
    )
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="label=/absolute/path/to/step.pt",
    )
    parser.add_argument("--include-initial", action="store_true")
    parser.add_argument("--only-outlier", action="store_true")
    parser.add_argument("--only-edge-probe", action="store_true")
    parser.add_argument("--perturb-feedback", action="store_true")
    parser.add_argument("--verified-receipt", type=Path)
    parser.add_argument("--verified-receipt-sha256")
    args = parser.parse_args(argv)
    require(
        args.include_initial or args.checkpoint,
        "fixed evaluation needs an initial state or a checkpoint",
    )
    require(
        not args.perturb_feedback or args.only_outlier,
        "feedback perturbation is a bounded outlier-only check",
    )
    require(
        not (args.only_outlier and args.only_edge_probe),
        "choose one bounded pointer probe",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    corpus = CertifiedPointerV05Corpus(
        args.certified_release,
        corpus_root=args.corpus_root,
        anchors=args.anchors,
        b3_source=args.b3_source,
        verifier_python=args.verifier_python,
        verification_output=args.output.with_name(
            args.output.stem + "-verification.json"
        ),
        image_index=args.image_index,
        arrow_root=args.arrow_root,
        image_certification=args.image_certification,
        accepted_b3_commit=args.b3_compiler_commit,
        verified_receipt=args.verified_receipt,
        verified_receipt_sha256=args.verified_receipt_sha256,
    )
    require(
        len(corpus) == 32, "fixed evaluation requires all 32 certified release members"
    )
    grammar = {
        label: i
        for i, label in enumerate(
            next(iter(corpus.records.values())).supervision["grammar_vocabulary"]
        )
    }
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=False
    )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    require(
        torch.cuda.is_available(), "fixed real-model evaluation needs the existing H100"
    )
    model = (
        CRSExpandedPointerCAD(
            qwen_model=str(args.model),
            dtype="bf16",
            use_lora=True,
            lora_rank=8,
            hidden_dim=2048,
            pointer_dim=128,
            grammar_vocab_size=len(grammar),
            registry_context_mode="TYPE_POOLED",
            use_native_brep=True,
            numeric_profile="v05",
            native_activation_checkpoint=True,
            native_efficient_attention=True,
            native_bf16_autocast=True,
        )
        .to("cuda")
        .eval()
    )
    release_hash, anchors_hash = (
        file_sha(args.certified_release / "manifest.json"),
        file_sha(args.anchors),
    )
    require(
        release_hash
        == "7d0c1eb13c82e90a75249a4f0835d3b46117dcc23eaf2c594e545493768def69",
        "release identity changed",
    )
    result = {
        "schema": "pointer-v05-fixed-ranking-diagnostic-v1",
        "release_manifest_sha256": release_hash,
        "anchors_sha256": anchors_hash,
        "seed": args.seed,
        "only_outlier": args.only_outlier,
        "only_edge_probe": args.only_edge_probe,
        "checkpoints": {},
    }
    if args.include_initial:
        digest = trainable_digest(model)
        print(
            json.dumps(
                {
                    "phase": "fixed_start",
                    "label": "initial",
                    "initial_trainable_sha256": digest,
                }
            ),
            flush=True,
        )
        result["checkpoints"]["initial"] = {
            "initial_trainable_sha256": digest,
            **_evaluate(
                model,
                corpus,
                collator,
                args.only_outlier,
                args.perturb_feedback,
                args.only_edge_probe,
            ),
        }
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for specification in args.checkpoint:
        require("=" in specification, "checkpoint must be label=path")
        label, value = specification.split("=", 1)
        require(
            label and label not in result["checkpoints"],
            "duplicate fixed-evaluation label",
        )
        path = Path(value)
        state = _load_checkpoint(model, path, release_hash, anchors_hash)
        model.eval()
        print(
            json.dumps(
                {
                    "phase": "fixed_start",
                    "label": label,
                    "checkpoint": str(path),
                    **state,
                }
            ),
            flush=True,
        )
        result["checkpoints"][label] = {
            "checkpoint": str(path),
            **state,
            **_evaluate(
                model,
                corpus,
                collator,
                args.only_outlier,
                args.perturb_feedback,
                args.only_edge_probe,
            ),
        }
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    corpus.close()
    print(
        json.dumps(
            {
                "phase": "fixed_complete",
                "output": str(args.output),
                "labels": list(result["checkpoints"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
