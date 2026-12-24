"""Qwen3.5 + one Label/Value head + one 128D Pointer head."""

from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pcad_extended.representation.grammar import (
    BANK_KINDS,
    LABELS,
    TOKEN_ID,
    VOCABULARY,
    parse,
    tokens_from_ids,
    stream,
    align_pointers,
    pointer_selections,
    bank_name,
)
from pcad_extended.representation.numeric import dequantize
from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.networks.geometry_encoder import (
    GeometryEncoder,
    restore_native_buffers,
)


def sigmoid_contrastive(scores, positive_indices):
    scores = scores.float()
    positive = torch.zeros_like(scores, dtype=torch.bool)
    positive[positive_indices] = True
    return -torch.where(positive, F.logsigmoid(scores), F.logsigmoid(-scores)).mean()


class PCADModel(nn.Module):
    def __init__(self, backbone, pointer_weight=1.0):
        super().__init__()
        self.pointer_weight = pointer_weight
        self.backbone = backbone
        hidden = backbone.config.text_config.hidden_size
        self.geometry = GeometryEncoder()
        self.value_embedding = nn.Embedding(len(VOCABULARY), hidden)
        self.value_head = nn.Linear(hidden, len(VOCABULARY))
        self.pointer_head = nn.Linear(hidden, 128, bias=False)
        self.feedback = nn.Linear(128, hidden, bias=False)
        self.context_projection = nn.Linear(128, hidden, bias=False)
        self.start_embedding = nn.Parameter(torch.zeros(hidden))
        self.log_tau = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self.backbone, "model"):
            self.backbone.model.visual.eval()
        return self

    def forward(
        self,
        inputs=None,
        payload=None,
        snapshot=None,
        native_root=None,
        *,
        actions=None,
        collect_metrics=True,
    ):
        # All trainable computation must be inside DDP.forward, including tails.
        if actions is not None:
            return self.action_losses(actions, collect_metrics=collect_metrics)
        if inputs is None:
            zero = self.value_head.weight.reshape(-1)[0] * 0.0
            return zero, {
                "value_loss": zero.detach(),
                "pointer_loss": zero.detach(),
                "pointer_events": 0,
            }
        return self.action_loss(
            inputs, payload, snapshot, native_root, collect_metrics=collect_metrics
        )

    def score(self, hidden, candidates, *, normalized_candidates=None):
        # Native may be BF16; ranking, normalization and loss remain FP32, as in B+.
        query = F.normalize(
            self.pointer_head(hidden.to(self.pointer_head.weight.dtype)).float(), dim=-1
        )
        normalized = (
            F.normalize(candidates.float(), dim=-1)
            if normalized_candidates is None
            else normalized_candidates
        )
        return normalized @ query * self.log_tau.exp().clamp(max=100)

    @torch.no_grad()
    def encode_conditioning(self, inputs):
        """Cache only frozen RGB/Utonia outputs for adjacent actions of one record."""
        mask = inputs["input_ids"] == self.backbone.config.image_token_id
        if mask.any():
            visual = self.backbone.model.visual
            inputs["visual_features"] = visual(
                inputs["pixel_values"].to(next(visual.parameters()).dtype),
                grid_thw=inputs["image_grid_thw"],
            ).pooler_output.detach()
        if hasattr(self, "point_conditioner"):
            from pcad_extended.conditioning.pointcloud import spatial_reduce

            features, coord = self.point_conditioner.encoder(inputs["point_cloud"])
            inputs["point_regions"] = tuple(
                x.detach()
                for x in spatial_reduce(
                    features, coord, self.point_conditioner.token_count
                )
            )
        return inputs

    def prefix(self, inputs, geometry):
        ids = inputs["input_ids"]
        embedding = self.backbone.get_input_embeddings()(ids)
        mask = ids == self.backbone.config.image_token_id
        if mask.any():
            features = inputs.get("visual_features")
            if features is None:
                visual = self.backbone.model.visual
                with torch.no_grad():
                    features = visual(
                        inputs["pixel_values"].to(next(visual.parameters()).dtype),
                        grid_thw=inputs["image_grid_thw"],
                    ).pooler_output
            if mask.sum() != len(features):
                raise ValueError("visual_prefix_alignment")
            embedding = embedding.masked_scatter(
                mask.unsqueeze(-1).expand_as(embedding),
                features.to(embedding.dtype).flatten(),
            )
        if hasattr(self, "point_conditioner"):
            if "point_cloud" not in inputs:
                raise ValueError("required_point_cloud_missing")
            if "point_regions" in inputs:
                projected, occupied = self.point_conditioner.project_regions(
                    *inputs["point_regions"]
                )
                tokens = projected[occupied]
            else:
                result = self.point_conditioner([inputs["point_cloud"]])
                tokens = result.embeddings[0, result.mask[0]]
            start, count = inputs["point_start"], inputs["point_count"]
            if count != len(tokens) or start + count != ids.shape[1] - 1:
                raise ValueError("point_prefix_alignment")
            embedding = embedding.clone()
            embedding[:, start : start + count] = tokens.to(embedding.dtype)
        if geometry:
            pooled = (
                torch.stack(list(geometry.values()))
                .mean(0)
                .to(self.context_projection.weight.dtype)
            )
            embedding = embedding.clone()
            embedding[:, -1] += self.context_projection(pooled).to(embedding.dtype)
        return embedding

    def encode_geometry(self, native_root, snapshot):
        # Same action-local Native BN / autocast / checkpoint policy as old B+.
        # Raw CPU inputs are captured before checkpoint; backward never reopens
        # files, even if a later action has evicted this record from the cache.
        prepare = getattr(self.geometry, "prepare", None)
        kwargs = (
            {"prepared": prepare(native_root, snapshot)} if prepare is not None else {}
        )
        enabled = (
            getattr(self, "native_bf16_autocast", False)
            and self.value_head.weight.device.type == "cuda"
        )
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if enabled
            else nullcontext()
        ):
            if self.training and getattr(self, "native_activation_checkpoint", False):
                return checkpoint(
                    self.geometry,
                    native_root,
                    snapshot,
                    **kwargs,
                    use_reentrant=False,
                    context_fn=lambda: (
                        nullcontext(),
                        restore_native_buffers(self.geometry),
                    ),
                )
            return self.geometry(native_root, snapshot, **kwargs)

    def action_prefix(self, inputs, geometry, snapshot):
        if hasattr(self, "entity_prefix"):
            prefix = self.prefix(inputs, {})
            extra = self.entity_prefix(snapshot, geometry, self).to(prefix.dtype)
            ids = inputs["input_ids"]
            new_ids = torch.cat(
                (ids, ids[:, -1:].expand(1, snapshot["extra_tokens"])), 1
            )
            state = prefix[:, -1:] + extra[:, -1:]
            prefix = torch.cat((prefix[:, :-1], extra[:, :-1], state), 1)
            if prefix.shape[1] != new_ids.shape[1]:
                raise ValueError("entity_prefix_alignment")
            return {
                **inputs,
                "input_ids": new_ids,
                "attention_mask": torch.ones_like(new_ids),
            }, prefix
        prefix = self.prefix(inputs, geometry)
        if not hasattr(self, "progress_projection"):
            return inputs, prefix
        history = snapshot["action_history"]
        if len(history) != snapshot["step_index"]:
            raise ValueError("action_history_length_mismatch")
        ids = inputs["input_ids"]
        names = torch.tensor(history, device=ids.device, dtype=torch.long)
        counts = [len(history)] + [
            len(snapshot["candidate_banks"][k]) for k in BANK_KINDS
        ]
        progress = self.progress_projection.weight.new_tensor(counts).log1p()
        state = prefix[:, -1:] + self.progress_projection(progress).to(prefix.dtype)
        tokens = self.value_embedding(names)[None].to(prefix.dtype)
        padded_ids = torch.cat((ids, ids[:, -1:].expand(1, len(history))), 1)
        return {**inputs, "input_ids": padded_ids}, torch.cat(
            (prefix[:, :-1], tokens, state), 1
        )

    def prepare_action(self, inputs, payload, snapshot, native_root):
        from pcad_extended.networks.qwen35 import position_ids

        keys = pointer_selections(payload["value_ids"], payload["pointer_values"])
        _, events = parse(
            tokens_from_ids(payload["value_ids"]),
            keys,
            terminal=payload["operation"] == "End",
        )
        device = self.value_head.weight.device
        labels = torch.tensor(payload["value_ids"], device=device)
        geometry = self.encode_geometry(native_root, snapshot)
        inputs, pref = self.action_prefix(inputs, geometry, snapshot)
        values = payload["value_ids"]
        depth_pos = None
        if (
            getattr(self, "depth_weight", 0)
            and snapshot["step_index"] == 1
            and values[0] == TOKEN_ID["<se>"]
            and TOKEN_ID["<one>"] in values
            and TOKEN_ID["<dist>"] in values
        ):
            depth_pos = values.index(TOKEN_ID["<dist>"]) + 1
        previous = torch.cat(
            (self.start_embedding[None, :], self.value_embedding(labels[:-1])), 0
        )
        slots = []
        banks = {}
        offsets = {}
        for event in events:
            kind = bank_name(event["slot"], event["field"])
            if kind not in banks:
                bank_keys = snapshot["candidate_banks"][kind]
                banks[kind] = torch.stack(
                    [geometry[key_string(k)] for k in bank_keys]
                ).float()
                offsets[kind] = {key_string(k): i for i, k in enumerate(bank_keys)}
            bank = banks[kind]
            target = offsets[kind][key_string(event["key"])]
            pos = event["position"]
            if pos + 1 < len(labels):
                previous = previous.clone()
                previous[pos + 1] += self.feedback(
                    bank[target].to(self.feedback.weight.dtype)
                )
            positive_indices = [
                offsets[kind][key_string(k)] for k in event["positive_keys"]
            ]
            slots.append((pos, bank, target, positive_indices))
        embeddings = torch.cat((pref, previous[None].to(pref.dtype)), 1)
        ids = torch.cat(
            (inputs["input_ids"], inputs["input_ids"][:, -1:].expand(1, len(labels))), 1
        )
        mask = torch.ones_like(ids)
        positions = position_ids(self.backbone, ids, mask, inputs.get("image_grid_thw"))
        return dict(
            embeddings=embeddings,
            depth_pos=depth_pos,
            mask=mask,
            positions=positions,
            prefix_length=pref.shape[1],
            labels=labels,
            slots=slots,
            previous=previous,
            geometry=geometry,
        )

    def finish_action(self, hidden, row, *, collect_metrics=True, return_details=False):
        labels = row["labels"]
        slots = row["slots"]
        start = row["prefix_length"]
        h = hidden[start : start + len(labels)]
        logits = self.value_head(h.to(self.value_head.weight.dtype)).float()
        value = F.cross_entropy(logits, labels)
        depth = value.new_zeros(())
        pos = row.get("depth_pos")
        if pos is not None:
            bins = logits[pos, len(LABELS) :]
            target = labels[pos] - len(LABELS)
            distance = (
                torch.arange(len(bins), device=bins.device) - target
            ).abs() / 1023
            depth = bins.softmax(0) @ distance
        # Old B+ caches normalized banks within one action's autograd graph.
        normalized = {
            id(bank): F.normalize(bank.float(), dim=-1)
            for bank in {id(s[1]): s[1] for s in slots}.values()
        }
        pointer_scores = [
            self.score(h[pos], bank, normalized_candidates=normalized[id(bank)])
            for pos, bank, target, positive in slots
        ]
        pointer_losses = [
            sigmoid_contrastive(scores, slot[3])
            for scores, slot in zip(pointer_scores, slots)
        ]
        pointer = torch.stack(pointer_losses).sum() if pointer_losses else value * 0
        details = {
            "value_loss": value,
            "depth_loss": depth,
            "depth_eligible": pos is not None,
            "pointer_loss": pointer,
            "pointer_events": len(slots),
            "token_count": len(labels),
        }
        if collect_metrics:
            predictions = logits.detach().argmax(-1)
            hits = [
                int(scores.detach().argmax()) in slot[3]
                for scores, slot in zip(pointer_scores, slots)
            ]
            details.update(
                first_prediction=int(predictions[0]),
                token_correct=int((predictions == labels).sum()),
                pointer_correct=sum(hits),
            )
            if not self.training:
                details.update(
                    token_predictions=predictions,
                    token_losses=F.cross_entropy(
                        logits.detach(), labels, reduction="none"
                    ),
                    end_probability=logits[0].detach().softmax(0)[TOKEN_ID["<em>"]],
                    first_top3=logits[0].detach().topk(3).indices,
                    depth_position=pos,
                    pointer_hits=[
                        (int(labels[s[0]]), len(s[1]), hit)
                        for s, hit in zip(slots, hits)
                    ],
                )
        if return_details:
            details.update(
                inputs=row["previous"], geometry=row["geometry"], slots=slots
            )
        return value + self.pointer_weight * pointer + getattr(
            self, "depth_weight", 0
        ) * depth, details

    def action_loss(
        self,
        inputs,
        payload,
        snapshot,
        native_root,
        return_details=False,
        collect_metrics=True,
    ):
        from pcad_extended.networks.qwen35 import language_forward

        row = self.prepare_action(inputs, payload, snapshot, native_root)
        h = language_forward(
            self.backbone, row["embeddings"], row["mask"], row["positions"]
        ).last_hidden_state[0]
        return self.finish_action(
            h, row, collect_metrics=collect_metrics, return_details=return_details
        )

    def action_losses(self, actions, *, collect_metrics=False):
        """Old B+ ragged Batch2: per-action Native/BN, one padded Qwen forward.

        Padding never reaches CE or pointer positions; each action keeps its own
        banks, prefix offsets, positive sets and selected-candidate feedback.
        """
        from pcad_extended.networks.qwen35 import language_forward

        if not 1 <= len(actions) <= 2:
            raise ValueError("bounded_batch1_or_batch2_required")
        rows = [self.prepare_action(*item) for item in actions]
        lengths = [r["embeddings"].shape[1] for r in rows]
        size = max(lengths)
        embeddings = torch.cat(
            [F.pad(r["embeddings"], (0, 0, 0, size - n)) for r, n in zip(rows, lengths)]
        )
        mask = torch.cat(
            [F.pad(r["mask"], (0, size - n)) for r, n in zip(rows, lengths)]
        )
        positions = (
            None
            if rows[0]["positions"] is None
            else torch.cat(
                [F.pad(r["positions"], (0, size - n)) for r, n in zip(rows, lengths)],
                dim=1,
            )
        )
        hidden = language_forward(
            self.backbone, embeddings, mask, positions
        ).last_hidden_state
        results = [
            self.finish_action(hidden[i], row, collect_metrics=collect_metrics)
            for i, row in enumerate(rows)
        ]
        return torch.stack([x[0] for x in results]), [x[1] for x in results]

    @torch.no_grad()
    def generate(
        self,
        inputs,
        snapshot,
        native_root,
        max_tokens=14770,
        *,
        max_context=20992,
        use_cache=True,
        trace=None,
    ):
        """Free values and free pointer choices; same parser derives all slots."""
        from pcad_extended.inference.decoding import ActionDecoder

        if self.training:
            raise ValueError("generation_requires_eval")
        geometry = self.encode_geometry(native_root, snapshot)
        inputs, pref = self.action_prefix(inputs, geometry, snapshot)
        ids = []
        selections = {}
        gen = None
        decision = None
        decoder = ActionDecoder(
            self.backbone, inputs, pref, max_tokens, max_context, use_cache
        )
        if trace is not None:
            trace.update(
                value_ids=[],
                pointer_values=[],
                kv_cache=use_cache,
                prefix_tokens=pref.shape[1],
            )
        feedback = self.start_embedding
        result = None
        for position in range(decoder.limit):
            h = decoder.step(feedback)
            logits = self.value_head(h.to(self.value_head.weight.dtype))
            if not torch.isfinite(logits).all():
                raise ValueError("generation_nonfinite_value_logits")
            token_id = int(logits.argmax())
            token = tokens_from_ids([token_id])[0]
            if trace is not None:
                trace["value_ids"].append(token_id)
                trace["pointer_values"].append("NA")
            if gen is None:
                gen = stream(terminal=token == "<em>")
                decision = next(gen)
            while decision.category == "peek":
                decision = gen.send(token)
            if decision.category == "numeric":
                value = dequantize(token, decision.slot)
            elif token in decision.choices:
                value = token
            else:
                raise ValueError("generated_invalid_grammar:" + str(token))
            ids.append(token_id)
            feedback = self.value_embedding.weight[token_id]
            try:
                decision = gen.send(value)
                if decision.category == "pointer":
                    bank_keys = snapshot["candidate_banks"][
                        bank_name(decision.slot, decision.field)
                    ]
                    if not bank_keys:
                        raise ValueError("generated_empty_bank:" + decision.slot)
                    bank = torch.stack([geometry[key_string(k)] for k in bank_keys])
                    scores = self.score(h, bank)
                    if not torch.isfinite(scores).all():
                        raise ValueError("generation_nonfinite_pointer_scores")
                    index = int(scores.argmax())
                    selected = bank_keys[index]
                    selections[position] = selected
                    if trace is not None:
                        trace["pointer_values"][-1] = selected
                    feedback = feedback + self.feedback(
                        bank[index].to(self.feedback.weight.dtype)
                    )
                    decision = gen.send(selected)
            except StopIteration as done:
                result = done.value
                break
        if result is None:
            raise ValueError(
                "generation_context_limit"
                if decoder.limit < max_tokens
                else "generation_token_limit"
            )
        return ids, align_pointers(ids, selections), result


def build_model(
    path,
    device="cpu",
    gradient_checkpointing=True,
    point_weights=None,
    *,
    native_bf16=False,
    require_fast_path=False,
    action_history=False,
    entity_prefix=False,
    depth_weight=0.0,
):
    from cad_backbones.qwen35 import load_qwen35, inject_lora

    if require_fast_path:
        from pcad_extended.training.performance import fast_path_status

        fast_path_status(required=True)
    backbone = load_qwen35(path, dtype=torch.bfloat16)
    inject_lora(backbone, rank=8, alpha=32, dropout=0.0, language=True, vision=False)
    # The pretrained text-vocabulary head is unused; there are only two CAD heads.
    if hasattr(backbone, "lm_head"):
        del backbone.lm_head
    if gradient_checkpointing:
        backbone.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = PCADModel(backbone)
    if action_history:
        model.progress_projection = nn.Linear(
            1 + len(BANK_KINDS), model.value_head.in_features, bias=False
        )
        nn.init.zeros_(model.progress_projection.weight)
    if entity_prefix:
        from pcad_extended.networks.entity_prefix import EntityPrefix
        from pcad_extended.networks.spatial import SpatialFusion

        if not action_history or point_weights is not None:
            raise ValueError("entity_prefix_requires_rgb_and_history")
        model.entity_prefix = EntityPrefix(model.value_head.in_features)
        model.geometry.spatial = SpatialFusion()
        del model.geometry.profile_projection
    model.depth_weight = depth_weight
    model.native_activation_checkpoint = gradient_checkpointing
    model.native_bf16_autocast = native_bf16
    if point_weights is not None:
        from pcad_extended.conditioning.pointcloud import (
            FrozenUtonia,
            PointCloudConditioner,
        )

        model.point_conditioner = PointCloudConditioner(
            FrozenUtonia(weights=point_weights, device=device),
            972,
            hidden_size=backbone.config.text_config.hidden_size,
            token_count=128,
        )
    return model.to(device)
