"""Descriptor-based losses for certified v0.5 and canonical v0.6 records."""

from __future__ import annotations
from pcad_extended.training.timing import forward_substage

from collections import Counter
import re
import torch
import torch.nn.functional as F

from .brep_bridge import FrozenCandidateKey
from .contracts import PointerType
from .selection import selection_role, teacher_masks, remaining_set_loss
from .native_v05 import V05, V06, V06_POINTER_MARKERS, canonical_digest, require


def action_inputs_v05(sequence, action_index, *, device=None):
    """Materialize only legitimate X, S_t and this action's causal token stream.

    The backbone applies causal attention within that stream. Numeric/TEXT
    values appear strictly after their prediction sites; current pointer
    feedback likewise begins strictly after its typed marker. No target-side
    annotations are passed as auxiliary model inputs.
    """
    action = next(
        a for a in sequence.action_boundaries if a.action_index == action_index
    )
    end = (
        sequence.input_ids.numel()
        if action is sequence.action_boundaries[-1]
        else action.end
    )
    ids = (
        torch.cat(
            (
                sequence.input_ids[: sequence.conditioning_end],
                sequence.input_ids[action.start : end],
            )
        )
        .unsqueeze(0)
        .to(device)
    )
    require(
        sequence.conditioning_end > 0 and action.start >= sequence.conditioning_end,
        "missing legitimate conditioning prefix",
    )

    def local(position):
        value = position - action.start + sequence.conditioning_end
        require(
            sequence.conditioning_end - 1 <= value < ids.shape[1],
            "prediction site escapes causal action",
        )
        return value

    return ids, torch.ones_like(ids), local


def _regression_stats(prediction, target, sources):
    errors = (prediction.detach().float() - target.detach().float()).reshape(-1)
    counts, absolute, squared = Counter(), Counter(), Counter()
    for source, error in zip(sources, errors):
        key = source["kind"] + "/" + source["unit"]
        counts[key] += 1
        absolute[key] += float(error.abs())
        squared[key] += float(error.square())
    return {
        "components": errors.numel(),
        "absolute_error_sum": float(errors.abs().sum()),
        "squared_error_sum": float(errors.square().sum()),
        "by_type_unit": {
            k: {
                "components": n,
                "absolute_error_sum": absolute[k],
                "squared_error_sum": squared[k],
            }
            for k, n in counts.items()
        },
    }


def text_logits(model, hidden):
    """Reuse the frozen Qwen language head; gradients flow to existing LoRA."""
    getter = getattr(model.base_model, "get_output_embeddings", None)
    head = getter() if getter is not None else None
    if head is not None:
        return head(hidden.to(head.weight.dtype)).float()
    if model.base_model_source == "tiny_smoke":
        # CPU causality fixtures use the existing tiny token embedding table.
        weight = model.base_model.get_input_embeddings().weight
        return F.linear(hidden.to(weight.dtype), weight).float()
    raise ValueError("variable TEXT needs the existing backbone language-output head")


def _size_bucket(size):
    if size == 1:
        return "1"
    if size <= 8:
        return "2-8"
    if size <= 32:
        return "9-32"
    if size <= 128:
        return "33-128"
    if size <= 512:
        return "129-512"
    return ">512"


def pointer_ranking_stats(logits_by_slot, sources):
    """Exact rank and loss diagnostics for certified single-positive slots."""
    require(
        len(logits_by_slot) == len(sources),
        "pointer diagnostic slots differ from target sources",
    )

    def list_key(source):
        return source["kind"], re.sub(r"\[\d+\]", "[]", source["field"])

    list_lengths = Counter(list_key(source) for source in sources)
    result = {
        "slots": 0,
        "any_positive_at_1": 0,
        "top3": 0,
        "reciprocal_rank_sum": 0.0,
        "rank_sum": 0,
        "margin_sum": 0.0,
        "margin_slots": 0,
        "bce_loss_sum": 0.0,
        "ce_loss_sum": 0.0,
        "positive_probability_sum": 0.0,
        "by_type": {},
        "by_bank_size": {},
        "by_list_size": {},
        "by_large_list": {},
    }

    def add(group, rank, margin, bce, ce, probability):
        group["slots"] = group.get("slots", 0) + 1
        group["any_positive_at_1"] = group.get("any_positive_at_1", 0) + int(rank == 1)
        group["top3"] = group.get("top3", 0) + int(rank <= 3)
        group["reciprocal_rank_sum"] = (
            group.get("reciprocal_rank_sum", 0.0) + 1.0 / rank
        )
        group["rank_sum"] = group.get("rank_sum", 0) + rank
        group["bce_loss_sum"] = group.get("bce_loss_sum", 0.0) + bce
        group["ce_loss_sum"] = group.get("ce_loss_sum", 0.0) + ce
        group["positive_probability_sum"] = (
            group.get("positive_probability_sum", 0.0) + probability
        )
        if margin is not None:
            group["margin_sum"] = group.get("margin_sum", 0.0) + margin
            group["margin_slots"] = group.get("margin_slots", 0) + 1

    for logits, source in zip(logits_by_slot, sources):
        index = source["target_index"]
        require(
            logits.ndim == 1 and 0 <= index < logits.numel(),
            "pointer diagnostic target escapes bank",
        )
        scores = logits.detach().float()
        rank = int((scores.argsort(descending=True) == index).nonzero()[0]) + 1
        other = torch.cat((scores[:index], scores[index + 1 :]))
        other = other[torch.isfinite(other)]
        margin = float(scores[index] - other.max()) if other.numel() else None
        positive = torch.zeros_like(scores)
        positive[index] = 1
        bce = float(
            F.binary_cross_entropy_with_logits(
                scores[torch.isfinite(scores)],
                positive[torch.isfinite(scores)],
                reduction="mean",
            )
        )
        ce = float(
            F.cross_entropy(
                scores.unsqueeze(0), torch.tensor([index], device=scores.device)
            )
        )
        probability = float(scores.softmax(0)[index])
        kind = source["kind"]
        bank_bucket = _size_bucket(scores.numel())
        list_length = list_lengths[list_key(source)]
        list_bucket = _size_bucket(list_length)
        for group in (
            result,
            result["by_type"].setdefault(kind, {}),
            result["by_bank_size"].setdefault(bank_bucket, {}),
            result["by_list_size"].setdefault(list_bucket, {}),
            result["by_large_list"].setdefault(
                ">=16" if list_length >= 16 else "<16", {}
            ),
        ):
            add(group, rank, margin, bce, ce, probability)
    return result


def _training_action_loss_certified(
    model,
    sequence,
    supervision,
    action_index,
    state,
    prepared_brep,
    *,
    expected_version,
    visual_features=None,
    return_details=False,
    collect_metrics=True,
    prepare_only=False,
    forward_output=None,
):
    require(
        sequence.supervision_version == expected_version
        and supervision["supervision_version"] == expected_version
        and model.numeric_profile == "v05",
        "certified loss requires matching supervision and numeric heads",
    )
    if expected_version == V06:
        require(
            model.grammar_head.out_features == 121,
            "pointer/0.3 requires the 121-label Grammar Head",
        )
    require(
        state.certified_snapshot is not None
        and state.certified_execution_id == supervision["execution"]["execution_id"]
        and state.action_index
        == action_index + supervision["execution"]["action_offset"],
        "loss has mixed execution or future/past geometry",
    )
    device = next(model.parameters()).device
    ids, mask, local = action_inputs_v05(sequence, action_index, device=device)
    pointers = [
        (i, t)
        for i, t in enumerate(sequence.pointer_positions)
        if t.action_index == action_index
    ]
    specs = []
    boundary = next(
        a
        for a in supervision["command"]["action_boundaries"]
        if a["action_index"] == action_index
    )
    operation = supervision["command"]["tokens"][boundary["start"]]
    for i, target in pointers:
        source = supervision["pointer_targets"][target.source_index]
        verified_source = supervision.get(
            "legacy_pointer_targets", supervision["pointer_targets"]
        )[target.source_index]
        if sequence.sketch_version:
            require(
                all(
                    source[k] == verified_source[k]
                    for k in (
                        "kind",
                        "target_index",
                        "target_candidate",
                        "candidate_bank",
                        "action_index",
                    )
                ),
                "v2 remapping changed pointer identity",
            )
            require(
                source["position"]
                == supervision["position_map"]["boundaries"][
                    verified_source["position"]
                ],
                "v2 pointer position differs from its original use site",
            )
            if state.certified_provenance["verified_pointer_targets"].get(
                source["position"]
            ) == canonical_digest(source):
                verified_source = source
        require(
            state.certified_provenance["verified_pointer_targets"].get(
                verified_source["position"]
            )
            == canonical_digest(verified_source),
            "pointer target lacks its verified execution-local use-site association",
        )
        bank = supervision["candidate_banks"][source["candidate_bank"]]
        rows = state.certified_provenance["state"]["candidates"][source["kind"]]
        require(
            bank["execution_id"] == state.certified_execution_id
            and bank["snapshot_step"] == state.action_index
            and [c["key"] for c in bank["candidates"]] == [c["key"] for c in rows],
            "loss bank identity/order differs",
        )
        index = source["target_index"]
        require(
            0 <= index < len(rows) and rows[index]["key"] == source["target_candidate"],
            "loss target bank row differs",
        )
        position = local(target.model_position)
        feedback = (
            sequence.feedback_positions[i]
            - next(
                a.start
                for a in sequence.action_boundaries
                if a.action_index == action_index
            )
            + sequence.conditioning_end
        )
        require(
            position < feedback <= ids.shape[1],
            "pointer target leaks through feedback boundary",
        )
        if expected_version == V06:
            marker = sequence.token_spans[target.command_position].token
            require(
                marker == V06_POINTER_MARKERS[source["kind"]],
                "pointer kind is not owned by its generated marker",
            )
            pointer_type = PointerType(
                "PTR_"
                + next(
                    kind
                    for kind, token in V06_POINTER_MARKERS.items()
                    if token == marker
                )
            )
        else:
            pointer_type = PointerType("PTR_" + source["kind"])
        specs.append(
            {
                "position": position,
                "feedback_position": feedback,
                "pointer_type": pointer_type,
                "target_index": index,
                "teacher_candidate_key": FrozenCandidateKey.from_dict(
                    source["target_candidate"]
                ),
                "logical_slot": (source["field"], source.get("subposition")),
                "selection_role": source.get("selection_role")
                or selection_role(
                    operation, source["field"], source["kind"], action_index
                ),
            }
        )
    forward_inputs = dict(
        input_ids=ids,
        attention_mask=mask,
        states=[state],
        pointer_specs=[specs],
        breps=[prepared_brep] if prepared_brep is not None else None,
        pixel_values=sequence.pixel_values,
        image_grid_thw=sequence.image_grid_thw,
        context_positions=[sequence.context_position],
        visual_token_positions=[sequence.visual_token_positions],
        visual_features=visual_features,
    )
    if sequence.sketch_version:
        forward_inputs["numeric_feedback"] = [
            [
                {**s, "model_position": local(s["model_position"])}
                for s in sequence.numeric_feedback
                if s["action_index"] == action_index
            ]
        ]
    if prepare_only:
        return forward_inputs
    output = (
        forward_output
        if forward_output is not None
        else model.forward_ragged(**forward_inputs)
    )
    with forward_substage("loss_pointer_scalar_record_text"):
        specs = (
            output.pointer_specs_by_example[0]
            if output.pointer_specs_by_example
            else specs
        )
        for (_, target), bank in zip(pointers, output.candidate_banks_by_example[0]):
            source = supervision["pointer_targets"][target.source_index]
            expected_keys = tuple(
                FrozenCandidateKey.from_dict(c["key"])
                for c in supervision["candidate_banks"][source["candidate_bank"]][
                    "candidates"
                ]
            )
            require(
                tuple(entry.external_key for entry in bank) == expected_keys,
                "scored bank differs from certified Native order",
            )
            require(
                bank.index_to_external(source["target_index"])
                == FrozenCandidateKey.from_dict(source["target_candidate"]),
                "scored target CandidateKey differs",
            )
        valid_masks, positives, multi_slots = teacher_masks(
            specs,
            output.candidate_banks_by_example[0],
            no_repeat=model.pointer_no_repeat,
            remaining_set=model.pointer_remaining_set,
        )
        grammar_indices = [
            i
            for i, t in enumerate(sequence.grammar_positions)
            if t.action_index == action_index
        ]
        grammar_logits = torch.stack(
            [
                output.grammar_logits[
                    0, local(sequence.grammar_positions[i].model_position)
                ]
                for i in grammar_indices
            ]
        )
        grammar_targets = sequence.grammar_targets[grammar_indices].to(device)
        scalar_indices = [
            i
            for i, t in enumerate(sequence.scalar_positions)
            if t.action_index == action_index
        ]
        scalar_predictions = (
            torch.stack(
                [
                    output.scalar_predictions[
                        0, local(sequence.scalar_positions[i].model_position)
                    ]
                    for i in scalar_indices
                ]
            )
            if scalar_indices
            else output.hidden_states.new_empty((0,))
        )
        scalar_targets = torch.tensor(
            [sequence.scalar_targets[i] for i in scalar_indices],
            device=device,
            dtype=torch.float32,
        )
        from .numeric_v2 import source_role

        target_config = getattr(model, "numeric_target_config", None)
        scalar_roles = [source_role(sequence.scalar_sources[i]) for i in scalar_indices]
        normalized_targets = (
            target_config.encode(scalar_targets, scalar_roles)
            if target_config
            else scalar_targets
        )
        root_offsets = [
            j
            for j, i in enumerate(scalar_indices)
            if sequence.scalar_sources[i].get("role") == "ResultBodyOrdinal"
        ]
        if scalar_indices:
            per_scalar = F.mse_loss(
                scalar_predictions.float(), normalized_targets, reduction="none"
            )
            if expected_version == V06 and root_offsets:
                root_mask = torch.zeros(
                    len(scalar_indices), device=device, dtype=torch.bool
                )
                root_mask[root_offsets] = True
                robust_root = F.smooth_l1_loss(
                    scalar_predictions.float(),
                    normalized_targets,
                    beta=1.0,
                    reduction="none",
                )
                per_scalar = torch.where(root_mask, robust_root, per_scalar)
            integer_head = getattr(model, "numeric_integer_head", None)
            integer_offsets = [j for j, r in enumerate(scalar_roles) if r == "integer"]
            if integer_head is not None and integer_offsets:
                integer_labels = scalar_targets[integer_offsets]
                if (
                    not torch.equal(integer_labels, integer_labels.round())
                    or bool((integer_labels < 0).any())
                    or bool((integer_labels >= integer_head.out_features).any())
                ):
                    raise ValueError(
                        "integer target outside explicit categorical vocabulary; no clamp"
                    )
                integer_hidden = torch.stack(
                    [
                        output.hidden_states[
                            0,
                            local(
                                sequence.scalar_positions[
                                    scalar_indices[j]
                                ].model_position
                            ),
                        ]
                        for j in integer_offsets
                    ]
                )
                integer_logits = integer_head(
                    integer_hidden.to(integer_head.weight.dtype)
                ).float()
                per_scalar = per_scalar.clone()
                per_scalar[integer_offsets] = F.cross_entropy(
                    integer_logits, integer_labels.long(), reduction="none"
                )
            v22_predictions = None
            if getattr(model, "sketch_version", None) == "sketch-v2.2":
                from .numeric_v22 import scalar_objective

                hs = torch.stack(
                    [
                        output.hidden_states[
                            0, local(sequence.scalar_positions[i].model_position)
                        ]
                        for i in scalar_indices
                    ]
                )
                base_predictions = target_config.decode(
                    scalar_predictions, scalar_roles
                )
                per_scalar, v22_predictions = scalar_objective(
                    model,
                    scalar_predictions,
                    hs,
                    scalar_targets,
                    [sequence.scalar_sources[i] for i in scalar_indices],
                    per_scalar,
                    base_predictions,
                )
            scalar_loss = per_scalar.mean()
        else:
            scalar_loss = output.hidden_states.sum() * 0.0
        record_predictions, record_targets, record_sources = {}, {}, {}
        for target, source in zip(
            sequence.structured_record_positions, sequence.structured_record_targets
        ):
            if target.action_index != action_index:
                continue
            kind = source["record_type"]
            require(
                source["numeric_owner"] == "record",
                "association-only record attempted an independent loss",
            )
            record_predictions.setdefault(kind, []).append(
                output.record_predictions[kind][0, local(target.model_position)]
            )
            record_targets.setdefault(kind, []).append(
                [c["value"] for c in source["components"]]
            )
            record_sources.setdefault(kind, []).extend(source["components"])
        record_predictions = {k: torch.stack(v) for k, v in record_predictions.items()}
        record_targets = {
            k: torch.tensor(v, device=device, dtype=torch.float32)
            for k, v in record_targets.items()
        }
        normalized_records = {
            k: target_config.encode(v, [source_role(c) for c in record_sources[k]])
            if target_config
            else v
            for k, v in record_targets.items()
        }
        record_loss = (
            torch.stack(
                [
                    F.mse_loss(v.float(), normalized_records[k])
                    for k, v in record_predictions.items()
                ]
            ).mean()
            if record_predictions
            else output.hidden_states.sum() * 0.0
        )
        # All diagnostics/public details remain SI, while the objective uses T1.
        if target_config:
            scalar_predictions = target_config.decode(scalar_predictions, scalar_roles)
            record_predictions = {
                k: target_config.decode(v, [source_role(c) for c in record_sources[k]])
                for k, v in record_predictions.items()
            }
        if (
            scalar_indices
            and getattr(model, "numeric_integer_head", None) is not None
            and integer_offsets
        ):
            scalar_predictions = scalar_predictions.clone()
            scalar_predictions[integer_offsets] = integer_logits.argmax(-1).float()
        if scalar_indices and getattr(model, "sketch_version", None) == "sketch-v2.2":
            scalar_predictions = v22_predictions
        loss, metrics = model.loss(
            grammar_logits=grammar_logits,
            grammar_targets=grammar_targets,
            pointer_logits=(),
            pointer_positive=(),
            scalar_loss=scalar_loss,
            record_loss=record_loss,
            pointer_objective="single_positive_ce",
        )
        pointer_loss, pointer_slots = remaining_set_loss(
            output.pointer_logits_by_example[0],
            positives,
            valid_masks,
            multi_slots,
            objective=model.pointer_set_objective,
        )
        pointer_loss = pointer_loss.to(loss.device)
        loss = loss + model.loss_fn.weights[1] * pointer_loss
        metrics["pointer"], metrics["valid_pointer_slots"] = pointer_loss, pointer_slots
        text_indices = [
            i
            for i, t in enumerate(sequence.text_positions)
            if t.action_index == action_index
        ]
        if text_indices:
            text_hidden = torch.stack(
                [
                    output.hidden_states[
                        0, local(sequence.text_positions[i].model_position)
                    ]
                    for i in text_indices
                ]
            )
            logits = text_logits(model, text_hidden)
            labels = torch.tensor(
                [sequence.text_targets[i] for i in text_indices], device=device
            )
            text_loss = F.cross_entropy(logits, labels)
        else:
            text_loss = output.hidden_states.sum() * 0.0
        loss = loss + text_loss
        metrics["text"] = text_loss
        channel_offsets = {
            channel: [
                j
                for j, i in enumerate(scalar_indices)
                if sequence.scalar_sources[i]["channel"] == channel
            ]
            for channel in ("parameter_targets", "geometry_scalar_targets")
        }
        require(
            sum(map(len, channel_offsets.values())) == len(scalar_indices),
            "silent scalar target drop",
        )
        # DDP consumes only the loss. Avoid unused ranking/regression diagnostics
        # and their per-component GPU-to-host synchronization in that hot path.
        # Evaluation/details callers retain all existing metrics by default.
        if not collect_metrics and not return_details:
            return loss, metrics
        text_correct = int((logits.argmax(-1) == labels).sum()) if text_indices else 0
        pointer_sources = [
            supervision["pointer_targets"][target.source_index]
            for _, target in pointers
        ]
        pointer_sources = [
            {**source, "target_index": spec["target_index"]}
            for source, spec in zip(pointer_sources, specs)
        ]
        metrics["pointer_stats"] = pointer_ranking_stats(
            output.pointer_logits_by_example[0], pointer_sources
        )
        metrics["grammar_stats"] = {
            "tokens": len(grammar_indices),
            "correct": int((grammar_logits.argmax(-1) == grammar_targets).sum()),
        }
        metrics["scalar_stats"] = _regression_stats(
            scalar_predictions,
            scalar_targets,
            [sequence.scalar_sources[i] for i in scalar_indices],
        )
        metrics["final_root_stats"] = _regression_stats(
            scalar_predictions[root_offsets],
            scalar_targets[root_offsets],
            [sequence.scalar_sources[scalar_indices[j]] for j in root_offsets],
        )
        metrics["scalar_channels"] = {}
        for channel, offsets in channel_offsets.items():
            metrics["scalar_channels"][channel] = _regression_stats(
                scalar_predictions[offsets],
                scalar_targets[offsets],
                [sequence.scalar_sources[scalar_indices[j]] for j in offsets],
            )
        metrics["record_stats"] = {
            k: _regression_stats(p, record_targets[k], record_sources[k])
            for k, p in record_predictions.items()
        }
        metrics["text_stats"] = {
            "subtokens": len(text_indices),
            "correct": text_correct,
        }
        metrics["accounting"] = {
            "grammar": len(grammar_indices),
            "pointer": len(pointers),
            "parameter_scalar": metrics["scalar_channels"]["parameter_targets"][
                "components"
            ],
            "geometry_scalar": metrics["scalar_channels"]["geometry_scalar_targets"][
                "components"
            ],
            "record_components": sum(len(v) for v in record_sources.values()),
            "text_subtokens": len(text_indices),
            "declaration_associations": sum(
                t["action_index"] == action_index for t in sequence.declarations
            ),
            "deterministic_ids": sum(
                t["action_index"] == action_index
                for t in sequence.deterministic_annotations
            ),
            "derived_annotations": sum(
                t["action_index"] == action_index for t in sequence.derived_annotations
            ),
            "record_associations": sum(
                t["action_index"] == action_index for t in sequence.record_associations
            ),
        }
        if return_details == "rankings":
            return (
                loss,
                metrics,
                {
                    "pointer": [
                        v.detach().float().cpu()
                        for v in output.pointer_logits_by_example[0]
                    ],
                    "grammar": grammar_logits.detach().float().cpu(),
                },
            )
        if return_details:
            with torch.no_grad():
                feedback_vectors = [
                    model.feedback_for(spec["pointer_type"], bank, spec["target_index"])
                    .detach()
                    .float()
                    .cpu()
                    for spec, bank in zip(specs, output.candidate_banks_by_example[0])
                ]
                input_embedding_norms = (
                    model.base_model.get_input_embeddings()(ids)[
                        0, [s["position"] for s in specs]
                    ]
                    .float()
                    .norm(dim=-1)
                    .cpu()
                    .tolist()
                    if specs
                    else []
                )
            details = {
                "grammar": grammar_logits.detach().float().cpu(),
                "pointer": [
                    v.detach().float().cpu()
                    for v in output.pointer_logits_by_example[0]
                ],
                "first_candidate_embeddings": (
                    output.candidate_banks_by_example[0][0]
                    .embeddings()
                    .detach()
                    .float()
                    .cpu()
                    if specs
                    else None
                ),
                "scalar": scalar_predictions.detach().float().cpu(),
                "record": {
                    k: v.detach().float().cpu() for k, v in record_predictions.items()
                },
                "action_tokens": ids.shape[1],
                "input_ids": ids.detach().cpu(),
                "attention_mask": mask.detach().cpu(),
                "candidate_keys": [
                    [entry.external_key for entry in bank]
                    for bank in output.candidate_banks_by_example[0]
                ],
                "hidden_states": output.hidden_states.detach().float().cpu(),
                "pointer_hidden": [
                    v.detach().float().cpu()
                    for v in output.pointer_hidden_by_example[0]
                ],
                "feedback_vectors": feedback_vectors,
                "input_embedding_norms": input_embedding_norms,
                "pointer_specs": specs,
            }
            return loss, metrics, details
        return loss, metrics


def training_action_loss_v05(
    model,
    sequence,
    supervision,
    action_index,
    state,
    prepared_brep,
    *,
    visual_features=None,
    return_details=False,
):
    return _training_action_loss_certified(
        model,
        sequence,
        supervision,
        action_index,
        state,
        prepared_brep,
        expected_version=V05,
        visual_features=visual_features,
        return_details=return_details,
    )


def training_action_loss_v06(
    model,
    sequence,
    supervision,
    action_index,
    state,
    prepared_brep,
    *,
    visual_features=None,
    return_details=False,
    collect_metrics=True,
):
    return _training_action_loss_certified(
        model,
        sequence,
        supervision,
        action_index,
        state,
        prepared_brep,
        expected_version=V06,
        visual_features=visual_features,
        return_details=return_details,
        collect_metrics=collect_metrics,
    )


def training_action_losses_v06(model, actions):
    """Experimental Qwen-only batching; Native BN batches stay action-local.

    Each item is (sequence, supervision, action index, state, brep, frozen visual
    features). Return independent action losses; callers must normalize by the
    total actions in the optimizer update, including any other microbatches.
    No trainable prefix activations are reused or detached.
    """
    from dataclasses import replace

    requests = [
        _training_action_loss_certified(
            model,
            *item[:5],
            expected_version=V06,
            visual_features=item[5],
            collect_metrics=False,
            prepare_only=True,
        )
        for item in actions
    ]
    require(bool(requests), "cannot batch zero actions")
    lengths = [r["input_ids"].shape[1] for r in requests]
    size = max(lengths)
    ids = torch.cat(
        [F.pad(r["input_ids"], (0, size - n)) for r, n in zip(requests, lengths)]
    )
    mask = torch.cat(
        [F.pad(r["attention_mask"], (0, size - n)) for r, n in zip(requests, lengths)]
    )
    kwargs = {
        name: [r[name][0] for r in requests]
        for name in (
            "states",
            "pointer_specs",
            "context_positions",
            "visual_token_positions",
        )
    }
    kwargs.update(
        {
            name: [r[name] for r in requests]
            for name in ("pixel_values", "image_grid_thw", "visual_features")
        }
    )
    if any("numeric_feedback" in r for r in requests):
        require(
            all("numeric_feedback" in r for r in requests),
            "cannot mix numeric feedback versions",
        )
        kwargs["numeric_feedback"] = [r["numeric_feedback"][0] for r in requests]
    require(
        all(r["breps"] is not None for r in requests),
        "batched certified actions need prepared Native states",
    )
    output = model.forward_ragged(
        input_ids=ids,
        attention_mask=mask,
        breps=[r["breps"][0] for r in requests],
        batch_backbone=True,
        **kwargs,
    )
    losses = []
    for i, (item, n) in enumerate(zip(actions, lengths)):
        row = replace(
            output,
            grammar_logits=output.grammar_logits[i : i + 1, :n],
            hidden_states=output.hidden_states[i : i + 1, :n],
            scalar_predictions=output.scalar_predictions[i : i + 1, :n],
            record_predictions={
                k: v[i : i + 1, :n] for k, v in output.record_predictions.items()
            },
            pointer_logits_by_example=(output.pointer_logits_by_example[i],),
            candidate_banks_by_example=(output.candidate_banks_by_example[i],),
            pointer_specs_by_example=(output.pointer_specs_by_example[i],),
        )
        loss, _ = _training_action_loss_certified(
            model,
            *item[:5],
            expected_version=V06,
            visual_features=item[5],
            collect_metrics=False,
            forward_output=row,
        )
        losses.append(loss)
    return losses
