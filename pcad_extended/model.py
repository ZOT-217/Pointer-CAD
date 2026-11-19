"""Qwen3.5 + one Label/Value head + one 128D Pointer head."""

from contextlib import contextmanager, nullcontext
from torch.utils.checkpoint import checkpoint
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .grammar import (
    VOCABULARY,
    TOKEN_ID,
    parse,
    tokens_from_ids,
    stream,
    align_pointers,
    pointer_selections,
    bank_name,
    BANK_KINDS,
)
from .numeric import dequantize
from .native_inputs import NativeInputCache
from .batchnorm import SurfaceInputBatchNorm


def key_string(key):
    return (key["kind"], key["owner"], key["local_index"])


def sigmoid_contrastive(scores, positive_indices):
    scores = scores.float()
    positive = torch.zeros_like(scores, dtype=torch.bool)
    positive[positive_indices] = True
    return -torch.where(positive, F.logsigmoid(scores), F.logsigmoid(-scores)).mean()


@contextmanager
def restore_native_buffers(module):
    # Same non-reentrant BN preservation as models/crs_pointercad/model.py.
    saved = {name: value.detach().clone() for name, value in module.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, value in module.named_buffers():
                value.copy_(saved[name])


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from models.brep_embed import (
            UVNetSurfaceEncoder,
            UVNetCurveEncoder,
            UVNetGraphEncoder,
            Fuse,
        )

        self.surface = UVNetSurfaceEncoder(8, 128)
        self.curve = UVNetCurveEncoder(12, 128)
        # Same BN equation/affine parameters; wide statistics prevent finite
        # Native curvature outliers from overflowing variance accumulation.
        self.surface.conv1[1] = SurfaceInputBatchNorm(64)
        self.fuse = Fuse(128)
        self.graph = UVNetGraphEncoder(128, 128, self.fuse, 128)
        self.face_projection = nn.Linear(256, 128)
        self.edge_projection = nn.Linear(256, 128)
        self.body_projection = nn.Linear(256, 128)
        self.loop_projection = nn.Sequential(nn.Linear(129, 128), nn.GELU())
        self.profile_projection = nn.Linear(140, 128)
        self.parameter_encoder = nn.Sequential(
            nn.Linear(12, 128), nn.GELU(), nn.Linear(128, 128)
        )
        self.reference_type = nn.Embedding(3, 128)
        self.role_projection = nn.Linear(3, 128, bias=False)
        self.input_cache = NativeInputCache()

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.body_projection.weight.device, dtype=torch.float32
        )

    def _curve(self, values):
        if len(values) == 1:
            return self.curve(torch.cat((values, values), 0))[:1]
        return self.curve(values)

    def parameters_embedding(self, values, kind=0, roles=()):
        if len(values) > 12:
            raise ValueError("parameter_arity")
        padded = self._tensor([*values, *([0.0] * (12 - len(values)))])
        flags = self._tensor(
            [
                float(role in roles)
                for role in ("construction", "feature_input", "projected")
            ]
        )
        return (
            self.parameter_encoder(padded)
            + self.reference_type.weight[kind]
            + self.role_projection(flags)
        )

    def prepare(self, root, snapshot):
        if snapshot.get("parameter_candidates"):
            raise ValueError("legacy_datum_snapshot_requires_strict_reencoding")
        for kind, bank in snapshot.get("candidate_banks", {}).items():
            if kind not in BANK_KINDS or any(k["kind"] != kind for k in bank):
                raise ValueError("strict_typed_candidate_bank_required")
        return self.input_cache.prepare(root, snapshot)

    def forward(self, root, snapshot, *, prepared=None):
        import dgl

        prepared = self.prepare(root, snapshot) if prepared is None else prepared
        embeddings = {}
        for owner, raw in zip(snapshot["owners"], prepared.owners):
            meta = raw.metadata
            faces = self._tensor(raw.faces)
            edges = self._tensor(raw.edges)
            loose = self._tensor(raw.loose)
            if not len(faces):
                raise ValueError("body_without_face_features")
            graph = dgl.graph(
                (raw.src, raw.dst), num_nodes=len(faces), device=faces.device
            )
            face = (
                self.surface(torch.cat((faces, faces), 0))[:1]
                if len(faces) == 1
                else self.surface(faces)
            )
            edge = (
                self._curve(torch.cat((edges, edges), 0))
                if len(edges)
                else face.new_empty((0, 128))
            )
            if len(edges):
                edge = self.fuse(graph, edge)
            # Existing GNN BatchNorm needs two rows for a singleton graph.
            if len(faces) == 1:
                graph = dgl.batch([graph, graph])
                ge, gf = self.graph(
                    graph, torch.cat((face, face), 0), torch.cat((edge, edge), 0)
                )
                gf = gf[:1]
                ge = ge[: len(edge)]
            else:
                ge, gf = self.graph(graph, face, edge)
            ff = self.face_projection(torch.cat((face, gf), -1))
            ee = self.edge_projection(torch.cat((edge, ge), -1))[: len(edges)]
            for k, v in zip(meta["keys"][0], ff):
                embeddings[key_string(k)] = v
            for k, v in zip(meta["keys"][1], ee):
                embeddings[key_string(k)] = v
            if len(loose):
                ll = self._curve(loose)
                context = gf.mean(0).expand(len(ll), -1)
                for k, v in zip(
                    meta["keys"][2], self.edge_projection(torch.cat((ll, context), -1))
                ):
                    embeddings[key_string(k)] = v
            # Complete 128D Face/GNN vectors, no 128→64 slicing.
            embeddings[("BODY", owner["owner"], 0)] = self.body_projection(
                torch.cat((ff.mean(0), ff.max(0).values))
            )
        if snapshot["profiles"] or snapshot["references"]:
            names = prepared.declared_names
            curve_embeddings = (
                self._curve(self._tensor(prepared.declared_curves)) if names else None
            )
            curves = dict(zip(names, curve_embeddings)) if names else {}
            for pid, p in snapshot["profiles"].items():
                loops = []
                for l in p["loops"]:
                    pooled = torch.stack([curves[n] for n in l["curves"]]).mean(0)
                    loops.append(
                        self.loop_projection(
                            torch.cat((pooled, self._tensor([float(l["outer"])])))
                        )
                    )
                embeddings[("PROFILE", pid, 0)] = self.profile_projection(
                    torch.cat((torch.stack(loops).mean(0), self._tensor(p["frame"])))
                )
            for rid, r in snapshot["references"].items():
                if "curve" in r:
                    v = (
                        curves[r["curve"]]
                        + self.reference_type.weight[2]
                        + self.role_projection(
                            self._tensor(
                                [
                                    float(k in r["roles"])
                                    for k in (
                                        "construction",
                                        "feature_input",
                                        "projected",
                                    )
                                ]
                            )
                        )
                    )
                else:
                    v = self.parameters_embedding(
                        r["parameters"], 0 if r["type"] == "Point3D" else 1, r["roles"]
                    )
                embeddings[("SKETCH_REFERENCE", rid, 0)] = v
        return embeddings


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
            from .pointcloud import spatial_reduce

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

    def prepare_action(self, inputs, payload, snapshot, native_root):
        from models.crs_pointercad.backbone_qwen35 import position_ids

        keys = pointer_selections(payload["value_ids"], payload["pointer_values"])
        _, events = parse(
            tokens_from_ids(payload["value_ids"]),
            keys,
            terminal=payload["operation"] == "End",
        )
        device = self.value_head.weight.device
        labels = torch.tensor(payload["value_ids"], device=device)
        geometry = self.encode_geometry(native_root, snapshot)
        pref = self.prefix(inputs, geometry)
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
            "pointer_loss": pointer,
            "pointer_events": len(slots),
            "token_count": len(labels),
        }
        if collect_metrics:
            details.update(
                token_correct=int((logits.detach().argmax(-1) == labels).sum()),
                pointer_correct=sum(
                    int(scores.detach().argmax()) in slot[3]
                    for scores, slot in zip(pointer_scores, slots)
                ),
            )
        if return_details:
            details.update(
                inputs=row["previous"], geometry=row["geometry"], slots=slots
            )
        return value + self.pointer_weight * pointer, details

    def action_loss(
        self,
        inputs,
        payload,
        snapshot,
        native_root,
        return_details=False,
        collect_metrics=True,
    ):
        from models.crs_pointercad.backbone_qwen35 import language_forward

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
        from models.crs_pointercad.backbone_qwen35 import language_forward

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
        from .decoding import ActionDecoder

        if self.training:
            raise ValueError("generation_requires_eval")
        geometry = self.encode_geometry(native_root, snapshot)
        pref = self.prefix(inputs, geometry)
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
):
    from models.crs_pointercad.backbone_qwen35 import load_qwen35, inject_lora

    if require_fast_path:
        from .performance import fast_path_status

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
    model.native_activation_checkpoint = gradient_checkpointing
    model.native_bf16_autocast = native_bf16
    if point_weights is not None:
        from .pointcloud import FrozenUtonia, PointCloudConditioner

        model.point_conditioner = PointCloudConditioner(
            FrozenUtonia(weights=point_weights, device=device),
            972,
            hidden_size=backbone.config.text_config.hidden_size,
            token_count=128,
        )
    return model.to(device)
