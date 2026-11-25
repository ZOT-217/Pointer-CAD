"""CRS-native Pointer-CAD model integrated with the real decoder path."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from pcad_extended.training.timing import forward_substage, timed_forward

from .candidates import CandidateBank, CandidateView, ContextView
from .contracts import ExecutionState, ExternalKey, ModelMode, PointerType
from .encoders import BodyCandidateEncoder, RegistryContextEncoder, default_encoders
from .edge_owner_context import EdgeOwnerContext
from .selection import (
    SelectionState,
    role_from_spec,
    teacher_order,
    teacher_masks,
    remaining_set_loss,
)
from .grammar import ActionAST
from .heads import ExpandedLoss, NumericHeads, PointerFeedback, TypedPointerHeads


def _resolve_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    values = {
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if value not in values:
        raise ValueError(f"unsupported Qwen dtype {value!r}")
    return values[value]


@contextmanager
def _restore_native_buffers(module):
    """Recomputed training activations must not update BatchNorm twice."""
    saved = {name: buffer.detach().clone() for name, buffer in module.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, buffer in module.named_buffers():
                buffer.copy_(saved[name])


class _TinyBackbone(nn.Module):
    """Dependency-light local backbone used only when no Qwen is requested."""

    def __init__(self, vocab_size: int, hidden_dim: int):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_dim)
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, nhead=max(1, min(8, hidden_dim // 8)), batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self, *, input_ids=None, inputs_embeds=None, attention_mask=None, **kwargs
    ):
        del input_ids, kwargs
        padding = (
            None if attention_mask is None else ~attention_mask.to(dtype=torch.bool)
        )
        length = inputs_embeds.shape[1]
        causal = torch.triu(
            torch.ones((length, length), device=inputs_embeds.device, dtype=torch.bool),
            diagonal=1,
        )
        return SimpleNamespace(
            last_hidden_state=self.encoder(
                inputs_embeds, mask=causal, src_key_padding_mask=padding
            )
        )


@dataclass
class ExpandedForward:
    grammar_logits: torch.Tensor
    pointer_logits: tuple[torch.Tensor, ...]
    candidate_banks: tuple[CandidateBank, ...]
    hidden_states: torch.Tensor
    context_features: torch.Tensor | None = None
    pointer_logits_by_example: tuple[tuple[torch.Tensor, ...], ...] = ()
    candidate_banks_by_example: tuple[tuple[CandidateBank, ...], ...] = ()
    scalar_predictions: torch.Tensor | None = None
    record_predictions: Mapping[str, torch.Tensor] | None = None
    pointer_hidden_by_example: tuple[tuple[torch.Tensor, ...], ...] = ()
    pointer_specs_by_example: tuple[tuple[Any, ...], ...] = ()


class CRSExpandedPointerCAD(nn.Module):
    mode = ModelMode.CRS_EXPANDED_POINTERCAD

    def __init__(
        self,
        hidden_dim: int = 256,
        grammar_vocab_size: int = 512,
        pointer_dim: int = 128,
        qwen_model: str | None = None,
        base_model: nn.Module | None = None,
        load_base_model: bool = True,
        vocab_size: int = 2048,
        dtype: str | torch.dtype = "bf16",
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        use_body_relative_age: bool = True,
        body_pooling: str = "mean",
        registry_context_mode: str = "NONE",
        enable_historical_face: bool = True,
        enable_historical_edge: bool = True,
        pointer_feedback: bool = True,
        typed_pointer_scales: bool = True,
        use_native_brep: bool = True,
        crv_channels: int = 12,
        surf_channels: int = 8,
        numeric_heads: bool = True,
        ragged_pointer_batching: bool = True,
        autoregressive_pointer_feedback: bool = True,
        numeric_profile: str = "v04",
        native_activation_checkpoint: bool = False,
        native_efficient_attention: bool = False,
        native_bf16_autocast: bool = False,
        edge_owner_context: bool = False,
        attention_implementation: str | None = None,
        vision_lora: bool = False,
        pointer_no_repeat: bool = False,
        pointer_remaining_set: bool = False,
        pointer_random_order: bool = False,
        pointer_set_objective: str = "bce",
        gnn_candidate_context: bool = False,
        gnn_context_scale: float = 0.1,
        gnn_feedback_mode: str = "raw",
    ):
        super().__init__()
        self.gnn_candidate_context = gnn_candidate_context
        self.gnn_context_scale = gnn_context_scale
        if gnn_feedback_mode not in ("raw", "graph_enriched"):
            raise ValueError("invalid graph feedback mode")
        self.gnn_feedback_mode = gnn_feedback_mode
        self.pointer_no_repeat = pointer_no_repeat
        self.pointer_remaining_set = pointer_remaining_set
        self.pointer_random_order = pointer_random_order
        self.pointer_set_objective = pointer_set_objective
        self.configured_base_model = qwen_model
        self.vlm_backbone = False
        self.qwen35_backbone = False
        self.vision_lora = vision_lora
        self.vision_forward_count = 0
        if base_model is not None:
            self.base_model = base_model
            self.qwen35_backbone = (
                getattr(base_model.config, "model_type", None) == "qwen3_5"
            )
            self.vlm_backbone = self.qwen35_backbone or all(
                hasattr(base_model, name)
                for name in ("visual", "model", "get_rope_index")
            )
            self.base_model_source = "injected"
            self.base_model_dtype = str(next(base_model.parameters()).dtype)
            self.peft_lora = False
        elif qwen_model is not None and load_base_model:
            try:
                torch_dtype = _resolve_dtype(dtype)
                from transformers import AutoConfig

                model_type = AutoConfig.from_pretrained(
                    qwen_model, local_files_only=True
                ).model_type
                self.qwen35_backbone = model_type == "qwen3_5"
                self.vlm_backbone = model_type in {"qwen2_5_vl", "qwen3_5"}
                if self.qwen35_backbone:
                    from .backbone_qwen35 import load_qwen35

                    self.base_model = load_qwen35(
                        qwen_model,
                        dtype=torch_dtype,
                        attention_implementation=attention_implementation or "sdpa",
                    )
                elif self.vlm_backbone:
                    from transformers import Qwen2_5_VLForConditionalGeneration

                    self.base_model = (
                        Qwen2_5_VLForConditionalGeneration.from_pretrained(
                            qwen_model,
                            torch_dtype=torch_dtype,
                            attn_implementation=attention_implementation
                            or "flash_attention_2",
                        )
                    )
                    self.base_model.requires_grad_(False)
                    self.base_model.visual.eval()
                elif model_type == "qwen2":
                    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

                    self.base_model = Qwen2Model.from_pretrained(
                        qwen_model, torch_dtype=torch_dtype
                    )
                else:
                    raise ValueError(f"unsupported backbone model_type: {model_type}")
                self.base_model_dtype = str(torch_dtype)
                self.peft_lora = False
                if self.qwen35_backbone:
                    from .backbone_qwen35 import inject_lora

                    inject_lora(
                        self.base_model,
                        rank=lora_rank,
                        alpha=lora_alpha,
                        dropout=lora_dropout,
                        language=use_lora,
                        vision=vision_lora,
                    )
                    self.peft_lora = use_lora
                elif use_lora:
                    from peft import (
                        LoraConfig,
                        TaskType,
                        get_peft_model,
                        inject_adapter_in_model,
                    )

                    lora_config = LoraConfig(
                        task_type=None if self.vlm_backbone else TaskType.CAUSAL_LM,
                        target_modules=[
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        ],
                        inference_mode=False,
                        r=lora_rank,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                    )
                    if self.vlm_backbone:
                        self.base_model.model = inject_adapter_in_model(
                            lora_config, self.base_model.model
                        )
                    else:
                        self.base_model = get_peft_model(self.base_model, lora_config)
                    self.peft_lora = True
                self.base_model_source = "pretrained"
            except Exception as exc:
                raise RuntimeError(
                    f"failed to load configured base_model {qwen_model!r}"
                ) from exc
        else:
            self.base_model = _TinyBackbone(vocab_size, hidden_dim)
            self.base_model_source = "tiny_smoke"
            self.base_model_dtype = str(next(self.base_model.parameters()).dtype)
            self.peft_lora = False
        if vision_lora and not self.qwen35_backbone:
            raise ValueError("vision_lora currently requires Qwen3.5")
        text_config = getattr(
            self.base_model.config, "text_config", self.base_model.config
        )
        self.hidden_dim = int(text_config.hidden_size)
        self.grammar_head = nn.Linear(self.hidden_dim, grammar_vocab_size)
        self.hidden_projection = nn.Identity()
        self.encoders = nn.ModuleDict()
        encoders = default_encoders()
        encoders[PointerType.BODY] = BodyCandidateEncoder(
            pooling=body_pooling, use_relative_age=use_body_relative_age
        )
        self.encoders.update(
            {ptype.value: encoder for ptype, encoder in encoders.items()}
        )
        self.registry_context = RegistryContextEncoder(
            self.hidden_dim, registry_context_mode
        )
        self.context_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.brep_projection = nn.Linear(pointer_dim, self.hidden_dim)
        self.query_heads = TypedPointerHeads(
            self.hidden_dim, pointer_dim, typed_pointer_scales
        )
        self.numeric_profile = numeric_profile
        self.numeric_heads = NumericHeads(self.hidden_dim, profile=numeric_profile)
        self.feedback = (
            PointerFeedback(self.hidden_dim, pointer_dim) if pointer_feedback else None
        )
        self.loss_fn = ExpandedLoss()
        self.numeric_heads_enabled = numeric_heads
        self.ragged_pointer_batching = ragged_pointer_batching
        self.autoregressive_pointer_feedback = autoregressive_pointer_feedback
        self.enable_historical_face = enable_historical_face
        self.enable_historical_edge = enable_historical_edge
        self.use_native_brep = use_native_brep
        self.native_activation_checkpoint = native_activation_checkpoint
        self.native_efficient_attention = native_efficient_attention
        self.native_bf16_autocast = native_bf16_autocast
        self.brep = None
        if use_native_brep:
            try:
                from pcad_extended.networks.brep import UVNetEmbedder

                self.brep = UVNetEmbedder(
                    crv_channels,
                    surf_channels,
                    pointer_dim,
                    pointer_dim,
                    self.hidden_dim,
                )
                if native_efficient_attention:
                    for layer in self.brep.graph_encoder.edge_conv_layers:
                        layer.need_attention_weights = False
            except ImportError:
                # Import is optional for dependency-light unit tests; production
                # configs with a DGL graph fail closed in _native_maps.
                self.brep = None
        self.edge_owner_context = (
            EdgeOwnerContext(pointer_dim) if edge_owner_context else None
        )

    @property
    def language_model(self):
        return (
            self.base_model.model.language_model
            if self.qwen35_backbone
            else self.base_model.model
        )

    @property
    def vision_model(self):
        return (
            self.base_model.model.visual
            if self.qwen35_backbone
            else self.base_model.visual
        )

    def training_config(self) -> dict[str, Any]:
        config = {
            "gnn_candidate_context": self.gnn_candidate_context,
            "gnn_context_scale": self.gnn_context_scale,
            "gnn_feedback_mode": self.gnn_feedback_mode,
            "pointer_no_repeat": self.pointer_no_repeat,
            "pointer_remaining_set": self.pointer_remaining_set,
            "pointer_random_order": self.pointer_random_order,
            "pointer_set_objective": self.pointer_set_objective,
            "dtype": self.base_model_dtype,
            "peft_lora": self.peft_lora,
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
            "frozen_parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if not parameter.requires_grad
            ),
            "lora_target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
            if self.peft_lora
            else [],
            "vlm_backbone": self.vlm_backbone,
            "vision_tower": "frozen" if self.vlm_backbone else None,
            "vision_merger": "frozen" if self.vlm_backbone else None,
            "trainable_groups": {
                name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                for name, module in (
                    ("language_lora", self.base_model),
                    ("context_adapter", self.context_projection),
                    ("brep_adapter", self.brep_projection),
                    ("feedback_adapter", self.feedback),
                    ("uvnet_gnn", self.brep),
                    ("typed_pointer_heads", self.query_heads),
                    ("semantic_candidate_encoders", self.encoders),
                    ("grammar_head", self.grammar_head),
                    ("scalar_record_heads", self.numeric_heads),
                    ("registry_context", self.registry_context),
                )
                if module is not None
            },
        }
        if self.edge_owner_context is not None:
            config["edge_owner_context"] = (
                "zero-initialized Linear(128,128,bias=False) of pre-action BODY embedding"
            )
            config["trainable_groups"]["edge_owner_context"] = sum(
                p.numel() for p in self.edge_owner_context.parameters()
            )
        if self.qwen35_backbone:
            from .backbone_qwen35 import LANGUAGE_TARGETS, lora_report

            config.update(
                backbone_type="qwen3_5",
                lora_target_modules=list(LANGUAGE_TARGETS) if self.peft_lora else [],
                vision_tower="lora" if self.vision_lora else "frozen",
                vision_merger="frozen",
                lora_coverage=lora_report(self.base_model),
            )
            config["trainable_groups"]["language_lora"] = sum(
                p.numel() for p in self.language_model.parameters() if p.requires_grad
            )
            config["trainable_groups"]["vision_lora"] = sum(
                p.numel() for p in self.vision_model.parameters() if p.requires_grad
            )
        return config

    @timed_forward("native_encoder_and_maps")
    def _native_maps(self, states: Sequence[ExecutionState], breps=None):
        maps = [
            (
                dict(state.native_face_embeddings),
                dict(state.native_edge_embeddings),
                dict(state.native_body_face_embeddings),
            )
            for state in states
        ]
        prepared = (
            breps
            if isinstance(breps, (list, tuple))
            and breps
            and hasattr(breps[0], "face_keys")
            else None
        )
        if prepared is not None:
            if self.brep is None:
                raise RuntimeError("native Pointer-CAD UV-Net encoder is unavailable")
            if len(prepared) != len(states):
                raise ValueError(
                    "prepared BRep batch does not align with execution states"
                )
            if (
                len(prepared) == 1
                and not prepared[0].face_keys
                and not prepared[0].edge_keys
            ):
                return maps
            import dgl

            device = next(self.brep.parameters()).device
            graphs = [item.graph.to(device) for item in prepared]
            if self.gnn_candidate_context:
                pointer_edge, pointer_face, graph_edge, graph_face = self.brep(
                    dgl.batch(graphs), return_pointer_context=True
                )
                maps = [(*row, {}) for row in maps]
                for i, item in enumerate(prepared):
                    maps[i][3].update(zip(item.edge_keys, graph_edge[i]))
                    maps[i][3].update(zip(item.face_keys, graph_face[i]))
            else:
                pointer_edge, pointer_face, _, _ = self.brep(dgl.batch(graphs))
            for batch_index, (state, item) in enumerate(zip(states, prepared)):
                if len(item.face_keys) != len(pointer_face[batch_index]) or len(
                    item.edge_keys
                ) != len(pointer_edge[batch_index]):
                    raise ValueError(
                        "prepared BRep rows do not match UV-Net output rows"
                    )
                face_rows = {
                    key: pointer_face[batch_index][index]
                    for index, key in enumerate(item.face_keys)
                }
                edge_rows = {
                    key: pointer_edge[batch_index][index]
                    for index, key in enumerate(item.edge_keys)
                }
                if item.loose_edge_keys:
                    features = torch.from_numpy(item.loose_edge_features).to(device)
                    if features.shape[0] == 1 and any(
                        isinstance(module, nn.BatchNorm1d) and module.training
                        for module in self.brep.curv_encoder.modules()
                    ):
                        # UVNetCurveEncoder contains BatchNorm1d; duplicate a
                        # singleton whenever its BN uses current batch statistics.
                        loose = self.brep.curv_encoder(
                            torch.cat((features, features), dim=0)
                        )[:1]
                    else:
                        loose = self.brep.curv_encoder(features)
                    edge_rows.update(
                        {
                            key: loose[index]
                            for index, key in enumerate(item.loose_edge_keys)
                        }
                    )
                maps[batch_index][0].update(face_rows)
                maps[batch_index][1].update(edge_rows)
                for key, embedding in face_rows.items():
                    owner = getattr(key, "owner", None)
                    if owner is not None:
                        maps[batch_index][2].setdefault(owner, []).append(embedding)
                        maps[batch_index][2].setdefault(
                            ExternalKey(str(owner)), []
                        ).append(embedding)
            return maps
        if breps is None or self.brep is None:
            for batch_index, state in enumerate(states):
                snapshot = state.active_brep_state
                if snapshot is None or not hasattr(snapshot, "candidates"):
                    continue
                try:
                    from cadquery2crs.representation import RefKind

                    face_candidates = tuple(
                        snapshot.candidates(RefKind.FACE, include_historical=True)
                    )
                    edge_candidates = tuple(
                        snapshot.candidates(RefKind.EDGE, include_historical=True)
                    )
                except Exception:
                    face_candidates = tuple(
                        snapshot.candidates("FACE", include_historical=True)
                    )
                    edge_candidates = tuple(
                        snapshot.candidates("EDGE", include_historical=True)
                    )
                if state.historical_face_provider is not None:
                    for candidate in face_candidates:
                        if getattr(candidate, "metadata", {}).get("historical"):
                            maps[batch_index][0][candidate.key] = (
                                state.historical_face_provider(candidate)
                            )
                if state.historical_edge_provider is not None:
                    for candidate in edge_candidates:
                        if getattr(candidate, "metadata", {}).get("historical"):
                            maps[batch_index][1][candidate.key] = (
                                state.historical_edge_provider(candidate)
                            )
            return maps
        try:
            pointer_edge, pointer_face, _, _ = self.brep(breps)
        except Exception as exc:
            raise RuntimeError(
                "native Pointer-CAD UV-Net B-Rep encoding failed"
            ) from exc
        for batch_index, state in enumerate(states):
            snapshot = state.active_brep_state
            if snapshot is None or not hasattr(snapshot, "candidates"):
                continue
            try:
                from cadquery2crs.representation import RefKind

                face_candidates = tuple(
                    snapshot.candidates(RefKind.FACE, include_historical=True)
                )
                edge_candidates = tuple(
                    snapshot.candidates(RefKind.EDGE, include_historical=True)
                )
            except Exception:
                face_candidates = tuple(
                    snapshot.candidates("FACE", include_historical=True)
                )
                edge_candidates = tuple(
                    snapshot.candidates("EDGE", include_historical=True)
                )
            active_faces = [
                candidate
                for candidate in face_candidates
                if not getattr(candidate, "metadata", {}).get("historical")
            ]
            active_edges = [
                candidate
                for candidate in edge_candidates
                if not getattr(candidate, "metadata", {}).get("historical")
            ]
            for candidate, embedding in zip(active_faces, pointer_face[batch_index]):
                maps[batch_index][0][candidate.key] = embedding
                if getattr(candidate, "owner", None) is not None:
                    maps[batch_index][2].setdefault(candidate.owner, []).append(
                        embedding
                    )
                    maps[batch_index][2].setdefault(
                        ExternalKey(str(candidate.owner)), []
                    ).append(embedding)
            for candidate, embedding in zip(active_edges, pointer_edge[batch_index]):
                maps[batch_index][1][candidate.key] = embedding
            if state.historical_face_provider is not None:
                for candidate in face_candidates:
                    if (
                        getattr(candidate, "metadata", {}).get("historical")
                        and candidate.key not in maps[batch_index][0]
                    ):
                        maps[batch_index][0][candidate.key] = (
                            state.historical_face_provider(candidate)
                        )
            if state.historical_edge_provider is not None:
                for candidate in edge_candidates:
                    if (
                        getattr(candidate, "metadata", {}).get("historical")
                        and candidate.key not in maps[batch_index][1]
                    ):
                        maps[batch_index][1][candidate.key] = (
                            state.historical_edge_provider(candidate)
                        )
        return maps

    def _inject_native_brep_tokens(
        self, embeddings: torch.Tensor, input_ids: torch.Tensor, breps
    ) -> torch.Tensor:
        """Preserve legacy Pointer-CAD graph-aware face/edge token context."""
        if (
            isinstance(breps, (list, tuple))
            and breps
            and hasattr(breps[0], "face_keys")
        ):
            # Prepared graphs have already passed through UV-Net in _native_maps.
            return embeddings
        if breps is None or self.brep is None:
            return embeddings
        edge_pointer, face_pointer, _, _ = self.brep(breps)
        edge_values = (
            torch.cat(tuple(edge_pointer), dim=0)
            if edge_pointer
            else embeddings.new_empty((0, 128))
        )
        face_values = (
            torch.cat(tuple(face_pointer), dim=0)
            if face_pointer
            else embeddings.new_empty((0, 128))
        )
        edge_mask = input_ids == 151667
        face_mask = input_ids == 151670
        result = embeddings.clone()
        if int(edge_mask.sum()) == edge_values.shape[0] and edge_values.shape[0]:
            result = result.masked_scatter(
                edge_mask.unsqueeze(-1),
                self.brep_projection(edge_values.to(result.dtype)).expand_as(
                    result[edge_mask]
                ),
            )
        if int(face_mask.sum()) == face_values.shape[0] and face_values.shape[0]:
            result = result.masked_scatter(
                face_mask.unsqueeze(-1),
                self.brep_projection(face_values.to(result.dtype)).expand_as(
                    result[face_mask]
                ),
            )
        return result

    def candidate_view(
        self,
        state: ExecutionState,
        pointer_type: PointerType,
        decoder_substate=None,
        *,
        native_maps=None,
        owner_body_cache=None,
    ) -> CandidateBank:
        encoders = {ptype: self.encoders[ptype.value] for ptype in PointerType}
        if native_maps is not None:
            face_map, edge_map, body_face_map = native_maps[:3]
            state = state.clone()
            state.native_face_embeddings = face_map
            state.native_edge_embeddings = edge_map
            state.native_body_face_embeddings = {
                key: tuple(value) for key, value in body_face_map.items()
            }
        view = CandidateView(state, encoders=encoders)
        bank = view.bank(pointer_type, decoder_substate)
        if (
            state.certified_snapshot is None
            and pointer_type is PointerType.FACE
            and not self.enable_historical_face
        ):
            bank = CandidateBank.build(
                pointer_type,
                [entry for entry in bank if not entry.legal_metadata.get("historical")],
            )
        if (
            state.certified_snapshot is None
            and pointer_type is PointerType.EDGE
            and not self.enable_historical_edge
        ):
            bank = CandidateBank.build(
                pointer_type,
                [entry for entry in bank if not entry.legal_metadata.get("historical")],
            )
        if (
            pointer_type is PointerType.EDGE
            and self.edge_owner_context is not None
            and len(bank)
        ):
            if owner_body_cache is None:
                body_bank = view.bank(PointerType.BODY)
            else:
                if "bank" not in owner_body_cache:
                    owner_body_cache["bank"] = view.bank(PointerType.BODY)
                body_bank = owner_body_cache["bank"]
            bank = self.edge_owner_context(state, bank, body_bank)
        if self.gnn_candidate_context and pointer_type in {
            PointerType.EDGE,
            PointerType.FACE,
        }:
            if native_maps is None or len(native_maps) != 4:
                raise ValueError(
                    "GNN scoring requires prepared Native adjacency/context"
                )
            entries = []
            for entry in bank:
                context = native_maps[3].get(entry.external_key)
                # Loose curves have no adjacency/GNN row; preserve their raw embedding.
                if context is None:
                    entries.append(entry)
                    continue
                base_feedback = entry.legal_metadata.get(
                    "edge_owner_base_embedding", entry.embedding
                )
                entries.append(
                    replace(
                        entry,
                        embedding=entry.embedding + self.gnn_context_scale * context,
                        legal_metadata={
                            **entry.legal_metadata,
                            "selection_base_feedback": base_feedback,
                            "selection_graph_feedback": base_feedback
                            + self.gnn_context_scale * context,
                        },
                    )
                )
            bank = CandidateBank.build(pointer_type, entries)
        return bank

    def _banks(
        self,
        state: ExecutionState,
        pointer_slots,
        decoder_substates=(),
        native_maps=None,
    ):
        owner_body_cache = {}
        return tuple(
            self.candidate_view(
                state,
                pointer_type,
                decoder_substates[index] if index < len(decoder_substates) else None,
                native_maps=native_maps,
                owner_body_cache=owner_body_cache,
            )
            for index, pointer_type in enumerate(pointer_slots)
        )

    def _context(self, state: ExecutionState, native_maps=None):
        encoders = {ptype: self.encoders[ptype.value] for ptype in PointerType}
        view_state = state
        if native_maps is not None:
            face_map, edge_map, body_face_map = native_maps[:3]
            view_state = state.clone()
            view_state.native_face_embeddings = face_map
            view_state.native_edge_embeddings = edge_map
            view_state.native_body_face_embeddings = {
                key: tuple(value) for key, value in body_face_map.items()
            }
        context_view = ContextView(
            view_state,
            CandidateView(view_state, encoders=encoders),
            self.registry_context,
        )
        features = context_view.features()
        if features.numel() == 0:
            return features
        return features.to(next(self.parameters()).device)

    def forward(
        self,
        hidden_states: torch.Tensor | None = None,
        state: ExecutionState | None = None,
        pointer_slots: Sequence[PointerType] = (),
        decoder_substates: Sequence[Mapping[str, Any] | None] = (),
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        breps=None,
        states: Sequence[ExecutionState] | None = None,
        pixel_values=None,
        image_grid_thw=None,
        context_position: int = 0,
        visual_token_positions: Sequence[int] = (),
        **kwargs,
    ) -> ExpandedForward:
        del kwargs
        state = state or (states[0] if states else ExecutionState())
        states = tuple(states or (state,))
        if (
            states
            and len(states) > 1
            and pointer_slots
            and isinstance(pointer_slots[0], (list, tuple))
        ):
            return self.forward_ragged(
                input_ids=input_ids,
                attention_mask=attention_mask,
                states=states,
                pointer_specs=pointer_slots,
                decoder_substates=decoder_substates,
                breps=breps,
            )
        native_maps = self._native_maps(states, breps)
        if input_ids is not None:
            embeddings, context = self._prepare_embeddings(
                input_ids,
                state,
                attention_mask=attention_mask,
                breps=breps,
                native_maps=native_maps[0] if native_maps else None,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                visual_token_positions=visual_token_positions,
                context_position=context_position,
            )
            position_ids = self._vlm_position_ids(
                input_ids, attention_mask, image_grid_thw
            )
            hidden_states = self._backbone_forward(
                embeddings, attention_mask, position_ids
            ).last_hidden_state
        elif hidden_states is None:
            raise ValueError(
                "CRSExpandedPointerCAD requires input_ids or hidden_states"
            )
        else:
            context = self._context(
                state, native_maps=native_maps[0] if native_maps else None
            )
        hidden_states = self.hidden_projection(hidden_states)
        grammar_logits = self.grammar_head(
            hidden_states.to(self.grammar_head.weight.dtype)
        )
        scalar_predictions, record_predictions = self.numeric_heads(hidden_states)
        slots = tuple(pointer_slots)
        if slots and len(states) > 1:
            raise ValueError(
                "batched pointer slots must be nested per-example; use forward_ragged"
            )
        banks = self._banks(
            state,
            slots,
            decoder_substates,
            native_maps=native_maps[0] if native_maps else None,
        )

        def slot_hidden(index):
            return (
                hidden_states[min(index, hidden_states.shape[0] - 1)]
                if hidden_states.ndim == 2
                else hidden_states[min(index, hidden_states.shape[0] - 1), -1]
            )

        pointer_logits = tuple(
            self.query_heads.score(slot_hidden(index), bank, ptype)
            for index, (ptype, bank) in enumerate(zip(slots, banks))
        )
        return ExpandedForward(
            grammar_logits,
            pointer_logits,
            banks,
            hidden_states,
            context,
            scalar_predictions=scalar_predictions,
            record_predictions=record_predictions,
        )

    def encode_visual(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Encode ordered views once; optional vision LoRA keeps the graph live."""
        if not self.vlm_backbone:
            raise ValueError("visual features require a multimodal backbone")
        visual = self.vision_model
        trainable = any(p.requires_grad for p in visual.parameters())
        visual.train(self.training if trainable else False)
        parameter = next(visual.parameters())
        with nullcontext() if trainable else torch.no_grad():
            features = visual(
                pixel_values.to(device=parameter.device, dtype=parameter.dtype),
                grid_thw=image_grid_thw.to(parameter.device),
            )
            if self.qwen35_backbone:
                features = features.pooler_output
        self.vision_forward_count += 1
        return features

    def _vlm_position_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ):
        if not self.vlm_backbone:
            return None
        grid = (
            image_grid_thw.to(input_ids.device) if image_grid_thw is not None else None
        )
        if self.qwen35_backbone:
            from .backbone_qwen35 import position_ids

            return position_ids(self.base_model, input_ids, attention_mask, grid)
        position_ids, _ = self.base_model.get_rope_index(
            input_ids, grid, None, None, attention_mask
        )
        return position_ids.to(input_ids.device)

    @timed_forward("qwen_backbone")
    def _backbone_forward(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ):
        if self.qwen35_backbone:
            from .backbone_qwen35 import language_forward

            return language_forward(
                self.base_model, embeddings, attention_mask, position_ids, **kwargs
            )
        if self.vlm_backbone:
            kwargs.setdefault("use_cache", False)
            return self.base_model.model(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )
        return self.base_model(
            inputs_embeds=embeddings, attention_mask=attention_mask, **kwargs
        )

    @timed_forward("embeddings_context")
    def _prepare_embeddings(
        self,
        input_ids: torch.Tensor,
        state: ExecutionState,
        *,
        attention_mask=None,
        breps=None,
        native_maps=None,
        pixel_values=None,
        image_grid_thw=None,
        visual_token_positions=(),
        context_position=0,
        visual_features=None,
    ):
        embeddings = self.base_model.get_input_embeddings()(input_ids)
        if self.vlm_backbone:
            image_mask = input_ids == self.base_model.config.image_token_id
            actual_positions = tuple(
                torch.nonzero(image_mask[0], as_tuple=False).flatten().tolist()
            )
            if visual_token_positions and actual_positions != tuple(
                visual_token_positions
            ):
                raise ValueError("visual token positions changed after action slicing")
            if actual_positions:
                if image_grid_thw is None or (
                    pixel_values is None and visual_features is None
                ):
                    raise ValueError(
                        "visual tokens require real image pixels and image grids"
                    )
                if self.vision_lora and self.training and visual_features is not None:
                    raise ValueError(
                        "vision LoRA training requires pixels inside each forward; do not reuse cached features"
                    )
                features = (
                    visual_features
                    if visual_features is not None
                    else self.encode_visual(pixel_values, image_grid_thw)
                )
                if len(actual_positions) != features.shape[0]:
                    raise ValueError(
                        "multimodal image features and image tokens do not match"
                    )
                embeddings = embeddings.masked_scatter(
                    image_mask.unsqueeze(-1).expand_as(embeddings),
                    features.to(embeddings.dtype).flatten(),
                )
            elif pixel_values is not None:
                raise ValueError(
                    "image pixels were supplied without Qwen visual tokens"
                )
        else:
            embeddings = self._inject_native_brep_tokens(embeddings, input_ids, breps)
        if (
            not 0 <= context_position < embeddings.shape[1]
            or context_position in visual_token_positions
        ):
            raise ValueError(
                "Stage2 context position overlaps or escapes visual tokens"
            )
        context = self._context(state, native_maps=native_maps)
        if context.numel():
            embeddings = embeddings.clone()
            embeddings[:, context_position, :] = embeddings[
                :, context_position, :
            ] + self.context_projection(context.mean(0)).to(embeddings.dtype)
        if native_maps is not None and native_maps[0]:
            native = (
                torch.stack(tuple(native_maps[0].values()))
                .mean(0)
                .to(
                    self.brep_projection.weight.device,
                    self.brep_projection.weight.dtype,
                )
            )
            embeddings = embeddings.clone()
            embeddings[:, context_position, :] = embeddings[
                :, context_position, :
            ] + self.brep_projection(native).to(embeddings.dtype)
        return embeddings, context

    @timed_forward("model_forward_ragged")
    def forward_ragged(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        states: Sequence[ExecutionState],
        pointer_specs: Sequence[Sequence[Any]],
        decoder_substates: Sequence[Sequence[Mapping[str, Any] | None]] = (),
        teacher_indices: Sequence[Sequence[int | None]] = (),
        feedback_positions: Sequence[Sequence[int]] = (),
        breps=None,
        pixel_values=None,
        image_grid_thw=None,
        context_positions: Sequence[int] = (),
        visual_token_positions: Sequence[Sequence[int]] = (),
        visual_features=None,
        batch_backbone: bool = False,
        numeric_feedback=(),
    ) -> ExpandedForward:
        """Loss-bearing autoregressive path for ragged pointer slots.

        Each example owns its state, banks, slot types, substates and candidate
        counts. GT feedback is placed at the explicit post-span boundaries
        before one causal backbone forward per action. Experimental
        ``batch_backbone=True`` combines the padded Qwen calls only; Native
        encoding and its training BatchNorm batches remain action-local.
        """
        if (
            len(states) != input_ids.shape[0]
            or len(pointer_specs) != input_ids.shape[0]
        ):
            raise ValueError("states and pointer_specs must align with input batch")
        hidden_rows, grammar_rows, scalar_rows = [], [], []
        record_rows = []
        pointer_rows, bank_rows, pointer_hidden_rows = [], [], []
        prepared_rows = []
        effective_specs = []
        for batch_index, state in enumerate(states):
            ids = input_ids[batch_index : batch_index + 1]
            mask = (
                attention_mask[batch_index : batch_index + 1]
                if attention_mask is not None
                else None
            )
            example_breps = (
                [breps[batch_index]]
                if isinstance(breps, (list, tuple))
                and breps
                and hasattr(breps[0], "face_keys")
                else breps
            )
            # Recompute UV-Net activations for complete large certified banks.
            # Preserve its original BatchNorm batches and one buffer update.
            checkpoint_native = (
                self.native_activation_checkpoint
                and self.training
                and state.certified_snapshot is not None
            )
            use_autocast = (
                self.native_bf16_autocast
                and state.certified_snapshot is not None
                and self.brep is not None
            )
            with (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_autocast
                else nullcontext()
            ):
                if checkpoint_native:
                    from torch.utils.checkpoint import checkpoint

                    native_maps = checkpoint(
                        self._native_maps,
                        (state,),
                        example_breps,
                        use_reentrant=False,
                        context_fn=lambda: (
                            nullcontext(),
                            _restore_native_buffers(self.brep),
                        ),
                    )[0]
                else:
                    native_maps = (
                        self._native_maps((state,), example_breps)[0]
                        if example_breps is not None
                        else self._native_maps((state,))[0]
                    )
            row_pixels = (
                pixel_values[batch_index]
                if isinstance(pixel_values, (list, tuple))
                else pixel_values
            )
            row_grid = (
                image_grid_thw[batch_index]
                if isinstance(image_grid_thw, (list, tuple))
                else image_grid_thw
            )
            row_features = (
                visual_features[batch_index]
                if isinstance(visual_features, (list, tuple))
                else visual_features
            )
            row_visual_positions = (
                visual_token_positions[batch_index]
                if batch_index < len(visual_token_positions)
                else ()
            )
            context_position = (
                context_positions[batch_index]
                if batch_index < len(context_positions)
                else 0
            )
            embeddings, context = self._prepare_embeddings(
                ids,
                state,
                attention_mask=mask,
                breps=example_breps,
                native_maps=native_maps,
                pixel_values=row_pixels,
                image_grid_thw=row_grid,
                visual_token_positions=row_visual_positions,
                context_position=context_position,
                visual_features=row_features,
            )
            if numeric_feedback:
                from .numeric_v2 import inject_numeric_feedback

                embeddings = inject_numeric_feedback(
                    self, embeddings, numeric_feedback[batch_index]
                )
            with forward_substage(
                "candidate_banks_feedback_positions", example_index=batch_index
            ):
                slots = teacher_order(
                    pointer_specs[batch_index],
                    randomize=self.training and self.pointer_random_order,
                    generator=getattr(self, "pointer_order_generator", None),
                )
                if (
                    self.pointer_no_repeat
                    or self.pointer_remaining_set
                    or self.pointer_random_order
                ):
                    if any(
                        not isinstance(slot, Mapping) or "selection_role" not in slot
                        for slot in slots
                    ):
                        raise ValueError(
                            "A/A+ requires explicit selection_role metadata on every logical slot"
                        )
                effective_specs.append(tuple(slots))
                selection_state = SelectionState.with_topology(
                    example_breps, getattr(self, "pointer_topology", False)
                )
                substates = (
                    decoder_substates[batch_index]
                    if batch_index < len(decoder_substates)
                    else ()
                )
                targets = (
                    teacher_indices[batch_index]
                    if batch_index < len(teacher_indices)
                    else ()
                )
                # Banks and teacher feedback are known before the training forward.
                # Build the complete causal embedding stream first, then execute the
                # backbone once. This removes the old one-forward-per-pointer loop.
                banks = []
                feedback_by_position = {}
                owner_body_cache = {}
                # Certified banks with no decoder substate are identical for every
                # slot of a type in this action. Keep the trainable graph attached:
                # all queries and feedback contribute gradients to the same bank.
                action_banks = {}
                for slot_index, slot in enumerate(slots):
                    if isinstance(slot, Mapping):
                        position = int(slot["position"])
                        feedback_position = slot.get("feedback_position")
                        pointer_type = slot["pointer_type"]
                        substate = slot.get("decoder_substate")
                        target_index = slot.get("target_index")
                        target_key = slot.get("target_key")
                    else:
                        position, pointer_type = slot
                        row_feedback = (
                            feedback_positions[batch_index]
                            if batch_index < len(feedback_positions)
                            else ()
                        )
                        feedback_position = (
                            row_feedback[slot_index]
                            if slot_index < len(row_feedback)
                            else None
                        )
                        substate = (
                            substates[slot_index]
                            if slot_index < len(substates)
                            else None
                        )
                        target_index = (
                            targets[slot_index] if slot_index < len(targets) else None
                        )
                        target_key = None
                    pointer_type = (
                        pointer_type
                        if isinstance(pointer_type, PointerType)
                        else PointerType(pointer_type)
                    )
                    if not 0 <= position < ids.shape[1]:
                        raise ValueError(
                            "pointer slot position is outside action sequence"
                        )
                    reusable = (
                        state.certified_snapshot is not None
                        and not substate
                        and getattr(self, "reuse_action_banks", True)
                    )
                    if reusable and pointer_type in action_banks:
                        bank = action_banks[pointer_type]
                    else:
                        bank = self.candidate_view(
                            state,
                            pointer_type,
                            substate,
                            native_maps=native_maps,
                            owner_body_cache=owner_body_cache,
                        )
                        if reusable:
                            action_banks[pointer_type] = bank
                    role = (
                        role_from_spec(slot)
                        if isinstance(slot, Mapping)
                        else role_from_spec({})
                    )
                    valid = selection_state.valid_mask(
                        bank, role, enabled=self.pointer_no_repeat
                    )
                    if isinstance(slot, dict):
                        slot["topology_valid_mask"] = valid
                    banks.append((position, pointer_type, bank, valid))
                    if target_key is not None:
                        if target_index is not None:
                            raise ValueError(
                                "pointer slot cannot specify both target_key and target_index"
                            )
                        target_index = bank.external_to_index(target_key)
                    if (
                        isinstance(slot, Mapping)
                        and slot.get("teacher_candidate_key") is not None
                    ):
                        # A compiler/storage remap may change rows; CandidateKey is authoritative.
                        target_index = bank.external_to_index(
                            slot["teacher_candidate_key"]
                        )
                        slot["target_index"] = target_index
                    if target_index is not None:
                        if not 0 <= int(target_index) < len(bank):
                            raise IndexError(
                                f"teacher target {target_index} is outside {pointer_type.value} bank"
                            )
                        selection_state.observe(
                            bank,
                            role,
                            int(target_index),
                            enforce=self.pointer_no_repeat,
                        )
                        feedback = self.feedback_for(
                            pointer_type, bank, int(target_index)
                        )
                        if self.feedback is not None:
                            if (
                                not isinstance(feedback_position, int)
                                or not position < feedback_position <= ids.shape[1]
                            ):
                                raise ValueError(
                                    "teacher pointer requires explicit post-span feedback_position"
                                )
                            feedback_by_position[feedback_position] = (
                                feedback_by_position.get(feedback_position, 0)
                                + feedback.to(embeddings.dtype)
                            )
                if feedback_by_position:
                    embeddings = embeddings.clone()
                for start, feedback in feedback_by_position.items():
                    embeddings[:, start:, :] = embeddings[:, start:, :] + feedback
                position_ids = self._vlm_position_ids(ids, mask, row_grid)
            if batch_backbone:
                prepared_rows.append((embeddings, position_ids, banks))
                continue
            prepared_rows.append(
                (
                    self._backbone_forward(
                        embeddings, mask, position_ids
                    ).last_hidden_state,
                    None,
                    banks,
                )
            )
        if batch_backbone:
            embeddings = torch.cat([row[0] for row in prepared_rows], dim=0)
            positions = [row[1] for row in prepared_rows]
            position_ids = (
                torch.cat(positions, dim=1) if positions[0] is not None else None
            )
            hidden = self._backbone_forward(
                embeddings, attention_mask, position_ids
            ).last_hidden_state
            prepared_rows = [
                (hidden[i : i + 1], None, row[2]) for i, row in enumerate(prepared_rows)
            ]
        with forward_substage("auxiliary_heads_and_output"):
            for final_hidden, _, banks in prepared_rows:
                example_logits, example_banks, example_hidden = [], [], []
                final_hidden = final_hidden.to(self.grammar_head.weight.dtype)
                score_embeddings = {}
                for position, pointer_type, bank, valid in banks:
                    h_j = final_hidden[:, position, :].squeeze(0)
                    example_hidden.append(h_j)
                    if id(bank) not in score_embeddings:
                        query_weight = self.query_heads.queries[
                            pointer_type.value
                        ].weight
                        score_embeddings[id(bank)] = torch.nn.functional.normalize(
                            bank.embeddings(
                                device=query_weight.device, dtype=query_weight.dtype
                            ),
                            dim=-1,
                            eps=1e-6,
                        )
                    scores = self.query_heads.score(
                        h_j,
                        bank,
                        pointer_type,
                        normalized_embeddings=score_embeddings[id(bank)],
                    )
                    example_logits.append(
                        scores.masked_fill(~valid.to(scores.device), -torch.inf)
                    )
                    example_banks.append(bank)
                hidden_rows.append(final_hidden.squeeze(0))
                grammar_rows.append(self.grammar_head(final_hidden.squeeze(0)))
                scalar_prediction, record_prediction = self.numeric_heads(
                    final_hidden.squeeze(0)
                )
                scalar_rows.append(scalar_prediction)
                record_rows.append(record_prediction)
                pointer_rows.append(tuple(example_logits))
                bank_rows.append(tuple(example_banks))
                pointer_hidden_rows.append(tuple(example_hidden))
            return ExpandedForward(
                grammar_logits=torch.stack(grammar_rows),
                pointer_logits=tuple(logit for row in pointer_rows for logit in row),
                candidate_banks=tuple(bank for row in bank_rows for bank in row),
                hidden_states=torch.stack(hidden_rows),
                context_features=None,
                pointer_logits_by_example=tuple(pointer_rows),
                candidate_banks_by_example=tuple(bank_rows),
                scalar_predictions=torch.stack(scalar_rows),
                record_predictions={
                    name: torch.stack([row[name] for row in record_rows])
                    for name in record_rows[0]
                },
                pointer_hidden_by_example=tuple(pointer_hidden_rows),
                pointer_specs_by_example=tuple(effective_specs),
            )

    def feedback_for(
        self, pointer_type: PointerType, bank: CandidateBank, selected_index: int
    ) -> torch.Tensor:
        if (
            getattr(self, "pointer_feedback_include_owner", False)
            and self.gnn_feedback_mode == "graph_enriched"
        ):
            # Unified v1 feeds the very same Native + owner + GNN candidate
            # representation used for scoring, including loose EDGE owner context.
            embedding = bank.entries[selected_index].embedding
            return (
                embedding.new_zeros(self.hidden_dim)
                if self.feedback is None
                else self.feedback(pointer_type, embedding)
            )
        original = (
            bank.entries[selected_index].legal_metadata.get("edge_owner_base_embedding")
            if pointer_type is PointerType.EDGE
            else None
        )
        original = bank.entries[selected_index].legal_metadata.get(
            "selection_base_feedback", original
        )
        if self.gnn_feedback_mode == "graph_enriched":
            original = bank.entries[selected_index].legal_metadata.get(
                "selection_graph_feedback", original
            )
        embedding = (
            original if original is not None else bank.entries[selected_index].embedding
        )
        return (
            embedding.new_zeros(self.hidden_dim)
            if self.feedback is None
            else self.feedback(pointer_type, embedding)
        )

    def teacher_forced_decode(
        self,
        input_ids,
        attention_mask,
        state: ExecutionState,
        pointer_positions: Sequence[int],
        pointer_types: Sequence[PointerType],
        recorded_indices: Sequence[int],
        feedback_positions: Sequence[int],
        decoder_substates=(),
        breps=None,
    ):
        """Run real base-LM hidden states and inject recorded GT feedback."""
        if (
            not len(pointer_positions)
            == len(pointer_types)
            == len(recorded_indices)
            == len(feedback_positions)
        ):
            raise ValueError(
                "teacher pointer positions and feedback boundaries must align"
            )
        embeddings = self.base_model.get_input_embeddings()(input_ids)
        native_maps = self._native_maps((state,), breps)[0]
        owner_body_cache = {}
        before = self.base_model(
            inputs_embeds=embeddings, attention_mask=attention_mask
        ).last_hidden_state
        selected = []
        for slot_index, (position, pointer_type, target_index) in enumerate(
            zip(pointer_positions, pointer_types, recorded_indices)
        ):
            boundary = feedback_positions[slot_index]
            if not position < boundary <= input_ids.shape[1]:
                raise ValueError(
                    "teacher feedback must follow its complete pointer span"
                )
            substate = (
                decoder_substates[slot_index]
                if slot_index < len(decoder_substates)
                else None
            )
            bank = self.candidate_view(
                state,
                pointer_type,
                substate,
                native_maps=native_maps,
                owner_body_cache=owner_body_cache,
            )
            if not 0 <= target_index < len(bank):
                raise IndexError("recorded GT pointer index is not in causal bank")
            selected.append(self.feedback_for(pointer_type, bank, target_index))
            if self.feedback is not None:
                embeddings = embeddings.clone()
                embeddings[:, boundary:, :] = embeddings[:, boundary:, :] + selected[
                    -1
                ].to(embeddings.dtype)
        after = self.base_model(
            inputs_embeds=embeddings, attention_mask=attention_mask
        ).last_hidden_state
        return {
            "hidden_before": before,
            "hidden_after": after,
            "feedback": tuple(selected),
        }

    @torch.no_grad()
    def inference_pointer_decode(
        self,
        input_ids,
        attention_mask,
        state: ExecutionState,
        pointer_positions: Sequence[int],
        pointer_types: Sequence[PointerType],
        decoder_substates=(),
        breps=None,
        *,
        feedback_positions: Sequence[int],
        use_cache: bool | None = None,
        return_logits: bool = False,
        pixel_values=None,
        image_grid_thw=None,
        context_position: int = 0,
        visual_token_positions: Sequence[int] = (),
        visual_features=None,
        selection_roles=(),
        eligibility_mode="off",
        numeric_feedback=(),
    ):
        """Incremental inference using ``past_key_values`` when available."""
        # Match forward_ragged and the live decoder Native precision so prefix
        # comparisons do not confound feedback with a different candidate bank.
        use_autocast = (
            self.native_bf16_autocast
            and state.certified_snapshot is not None
            and self.brep is not None
        )
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_autocast
            else nullcontext()
        ):
            native_maps = self._native_maps((state,), breps)[0]
        owner_body_cache = {}
        embeddings, _ = self._prepare_embeddings(
            input_ids,
            state,
            attention_mask=attention_mask,
            breps=breps,
            native_maps=native_maps,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            context_position=context_position,
            visual_token_positions=visual_token_positions,
            visual_features=visual_features,
        )
        position_ids = self._vlm_position_ids(input_ids, attention_mask, image_grid_thw)
        if numeric_feedback:
            from .numeric_v2 import inject_numeric_feedback

            embeddings = inject_numeric_feedback(self, embeddings, numeric_feedback)
        selections = []
        logit_rows = []
        selection_state = SelectionState.with_topology(
            breps, getattr(self, "pointer_topology", False)
        )
        decode_banks = {}
        if self.pointer_no_repeat and len(selection_roles) != len(pointer_positions):
            raise ValueError(
                "A decoding requires a semantic role for every logical pointer slot"
            )
        if len(pointer_positions) != len(pointer_types) or len(
            set(pointer_positions)
        ) != len(pointer_positions):
            raise ValueError("pointer positions/types must be unique and aligned")
        if tuple(pointer_positions) != tuple(sorted(pointer_positions)):
            raise ValueError("pointer positions must be in causal order")
        if any(
            not 0 <= int(position) < input_ids.shape[1]
            for position in pointer_positions
        ):
            raise ValueError("pointer position is outside input sequence")
        if len(feedback_positions) != len(pointer_positions):
            raise ValueError(
                "pointer feedback boundaries must align with pointer positions"
            )
        if any(
            not position < boundary <= input_ids.shape[1]
            for position, boundary in zip(pointer_positions, feedback_positions)
        ):
            raise ValueError("predicted feedback must follow its complete pointer span")
        if any(
            boundary > next_position
            for boundary, next_position in zip(
                feedback_positions, pointer_positions[1:]
            )
        ):
            raise ValueError("pointer spans overlap or are out of causal order")
        past, start = None, 0
        cached = (
            bool(getattr(self.base_model.config, "use_cache", True))
            and not isinstance(self.base_model, _TinyBackbone)
            if use_cache is None
            else use_cache
        )
        if cached and isinstance(self.base_model, _TinyBackbone):
            raise ValueError("tiny smoke backbone does not support KV cache")
        embeddings = embeddings.clone()
        # Prefill up to each actual pointer decision in one call. Feedback is
        # added only beyond its span, so previously cached tokens never change.
        for slot_index, (position, pointer_type) in enumerate(
            zip(pointer_positions, pointer_types)
        ):
            end = int(position) + 1
            chunk_start = start if cached else 0
            kwargs = {"past_key_values": past, "use_cache": True} if cached else {}
            if cached:
                kwargs["cache_position"] = torch.arange(
                    chunk_start, end, device=embeddings.device
                )
            outputs = self._backbone_forward(
                embeddings[:, chunk_start:end],
                attention_mask[:, :end] if attention_mask is not None else None,
                position_ids[..., chunk_start:end]
                if position_ids is not None
                else None,
                **kwargs,
            )
            if cached:
                past = getattr(outputs, "past_key_values", None)
                if past is None:
                    raise ValueError("backbone did not return requested KV cache")
            hidden = outputs.last_hidden_state[:, -1]
            start = end
            substate = (
                decoder_substates[slot_index]
                if slot_index < len(decoder_substates)
                else None
            )
            if not substate and pointer_type in decode_banks:
                bank = decode_banks[pointer_type]
            else:
                bank = self.candidate_view(
                    state,
                    pointer_type,
                    substate,
                    native_maps=native_maps,
                    owner_body_cache=owner_body_cache,
                )
                if not substate:
                    decode_banks[pointer_type] = bank
            logits = self.query_heads.score(hidden.squeeze(0), bank, pointer_type)
            role = (
                selection_roles[slot_index] if selection_roles else role_from_spec({})
            )
            from .eligibility import operation_local_mask

            eligible = operation_local_mask(
                bank, role, state, selection_state, mode=eligibility_mode
            )
            logits = logits.masked_fill(~eligible.to(logits.device), -torch.inf)
            logits, _ = selection_state.mask_scores(
                logits, bank, role, enabled=self.pointer_no_repeat
            )
            if not bool(torch.isfinite(logits).any()):
                raise ValueError(
                    "selection exhausted its operation-local eligible bank"
                )
            logit_rows.append(logits)
            selected_index = int(logits.argmax())
            selection_state.observe(
                bank, role, selected_index, enforce=self.pointer_no_repeat
            )
            selections.append(
                (pointer_type, selected_index, bank.index_to_external(selected_index))
            )
            if self.feedback is not None:
                feedback = self.feedback_for(pointer_type, bank, selected_index)
                embeddings[:, feedback_positions[slot_index] :] += feedback.to(
                    embeddings.dtype
                )
        return (selections, tuple(logit_rows)) if return_logits else selections

    @torch.no_grad()
    def bounded_decode_and_execute(
        self,
        input_ids,
        attention_mask,
        state: ExecutionState,
        pointer_positions: Sequence[int],
        pointer_types: Sequence[PointerType],
        operation: str,
        fields_builder,
        executor,
        decoder_substates=(),
        breps=None,
        *,
        feedback_positions: Sequence[int],
        selection_roles=(),
    ):
        """Inference smoke boundary: predicted pointers -> AST -> causal executor."""
        selections = self.inference_pointer_decode(
            input_ids,
            attention_mask,
            state,
            pointer_positions,
            pointer_types,
            decoder_substates=decoder_substates,
            breps=breps,
            feedback_positions=feedback_positions,
            selection_roles=selection_roles,
        )
        action = self.decode_action(operation, fields_builder(selections))
        execution = self.execute_decoded(executor, state, action)
        return {"selections": selections, "action": action, "execution": execution}

    def decode_action(
        self, operation: str, fields: Mapping[str, Any], declarations=()
    ) -> ActionAST:
        action = ActionAST(operation, fields, tuple(declarations))
        action.validate()
        return action

    def execute_decoded(self, executor, state: ExecutionState, action: ActionAST):
        action.validate()
        return executor(state, action.to_crs_semantics())

    def loss(
        self,
        *,
        grammar_logits=None,
        grammar_targets=None,
        pointer_logits=(),
        pointer_positive=(),
        scalar_loss=None,
        record_loss=None,
        scalar_predictions=None,
        scalar_targets=None,
        record_predictions=None,
        record_targets=None,
        pointer_objective="bce",
        pointer_valid_masks=None,
    ):
        return self.loss_fn(
            grammar_logits,
            grammar_targets,
            pointer_logits,
            pointer_positive,
            scalar_loss,
            record_loss,
            scalar_predictions,
            scalar_targets,
            record_predictions,
            record_targets,
            pointer_objective,
            pointer_valid_masks,
        )

    def training_loss(
        self,
        output: ExpandedForward,
        *,
        grammar_targets,
        pointer_positive=(),
        scalar_targets=None,
        record_targets=None,
    ):
        """Canonical loss entry point for a model forward result."""
        logits = output.pointer_logits_by_example or (output.pointer_logits,)
        selection_objective = (
            self.pointer_no_repeat
            or self.pointer_remaining_set
            or self.pointer_random_order
        )
        if selection_objective:
            if not output.pointer_specs_by_example:
                raise ValueError(
                    "A/A+ training_loss requires forward_ragged logical pointer specs"
                )
            valid, positives, multi = [], [], []
            for specs, banks in zip(
                output.pointer_specs_by_example, output.candidate_banks_by_example
            ):
                row_valid, row_positive, row_multi = teacher_masks(
                    specs,
                    banks,
                    no_repeat=self.pointer_no_repeat,
                    remaining_set=self.pointer_remaining_set,
                )
                valid.extend(row_valid)
                positives.extend(row_positive)
                multi.extend(row_multi)
            pointer, slots = remaining_set_loss(
                output.pointer_logits,
                positives,
                valid,
                multi,
                objective=self.pointer_set_objective,
            )
        loss, metrics = self.loss(
            grammar_logits=output.grammar_logits,
            grammar_targets=grammar_targets,
            pointer_logits=() if selection_objective else logits,
            pointer_positive=() if selection_objective else pointer_positive,
            scalar_predictions=output.scalar_predictions,
            scalar_targets=scalar_targets,
            record_predictions=output.record_predictions,
            record_targets=record_targets,
        )
        if selection_objective:
            pointer = pointer.to(loss.device)
            loss = loss + self.loss_fn.weights[1] * pointer
            metrics["pointer"], metrics["valid_pointer_slots"] = pointer, slots
        return loss, metrics


def build_pointercad(mode: str = ModelMode.LEGACY_POINTERCAD, **kwargs):
    mode = mode if isinstance(mode, ModelMode) else ModelMode(mode)
    if mode is ModelMode.CRS_EXPANDED_POINTERCAD:
        return CRSExpandedPointerCAD(**kwargs)
    from models.pointercad import PointerCAD

    return PointerCAD(**kwargs)
