"""Loss-bearing action-level training from frozen Stage2 sequences."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import OrderedDict
from typing import Any, Mapping

import torch

from .brep_bridge import FrozenCandidateKey, PackedV2Record, load_prepared_state
from .contracts import ExternalKey, PointerType
from .heads import RECORD_DIMS
from .images import Stage2ImageManifest, Zero2CADArrowImageProvider
from .sequence import Stage2Sequence


_RECORD_FIELDS = {
    "POINT3": ("x", "y", "z"),
    "VECTOR3": ("x", "y", "z"),
    "DIRECTION3": ("x", "y", "z"),
    "AXIS3": ("origin", "direction", "length"),
    "PLANE3": ("origin", "normal", "x_axis"),
    "FRAME3": ("origin", "x_axis", "y_axis", "z_axis"),
}


def _record_values(record: Mapping[str, Any]) -> list[float]:
    kind = str(record["record_type"])
    fields = record["fields"]
    if kind not in _RECORD_FIELDS:
        raise ValueError(f"unsupported numeric record type {kind!r}")

    def flatten(value):
        if isinstance(value, Mapping):
            keys = (
                ("x", "y", "z")
                if set(value) == {"x", "y", "z"}
                else tuple(sorted(value))
            )
            return [number for key in keys for number in flatten(value[key])]
        if isinstance(value, (tuple, list)):
            return [number for item in value for number in flatten(item)]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("structured numeric target contains a nonnumeric field")
        return [float(value)]

    values = [
        number for field in _RECORD_FIELDS[kind] for number in flatten(fields[field])
    ]
    if len(values) != RECORD_DIMS[kind]:
        raise ValueError(
            f"{kind} target has {len(values)} components; expected {RECORD_DIMS[kind]}"
        )
    return values


def _target_key(value: Mapping[str, Any]):
    kind = str(value["kind"])
    if kind in {"FACE", "EDGE"}:
        return FrozenCandidateKey.from_dict(value)
    return ExternalKey(str(value["owner"]))


class PreparedStage2Corpus:
    """Index a prepared sidecar against the exact frozen manifest hash."""

    def __init__(
        self,
        frozen_root: str | Path,
        prepared_root: str | Path,
        image_manifest: str | Path | None = None,
        *,
        arrow_image_index: str | Path | None = None,
        arrow_dataset_root: str | Path | None = None,
        native_backend: str = "v1",
        record_cache_bytes: int = 128 << 20,
    ):
        self.frozen_root = Path(frozen_root).resolve()
        self.prepared_root = Path(prepared_root).resolve()
        manifest_path = self.prepared_root / (
            "provisional_manifest.json" if native_backend == "v2" else "manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_format = (
            "stage2a3-native-input-v2-provisional-v1"
            if native_backend == "v2"
            else "stage2a3-native-input-v1"
        )
        if manifest.get("format") != expected_format:
            raise ValueError("unsupported prepared Stage2 geometry format")
        self.native_backend = native_backend
        self.native_record_root = Path(
            manifest.get("native_record_root", self.prepared_root)
        ).resolve()
        self.record_cache_bytes = record_cache_bytes
        self._record_cache = None
        self._record_cache_identity = None
        self._record_cache_pid = None
        self._verified_records = OrderedDict()
        self.cache_stats = {
            "pack_hashes": 0,
            "pack_hash_bytes": 0,
            "pack_hash_seconds": 0.0,
            "verified_reuses": 0,
            "record_evictions": 0,
            "owner_evictions": 0,
            "owner_cache_hits": 0,
            "owner_cache_misses": 0,
        }
        digest = hashlib.sha256()
        with (self.frozen_root / "manifest.json").open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        frozen_sha = digest.hexdigest()
        if manifest["frozen_manifest_sha256"] != frozen_sha:
            raise ValueError("prepared geometry belongs to a different frozen manifest")
        self.entries = {tuple(item["identity"]): item for item in manifest["entries"]}
        if image_manifest is not None and arrow_image_index is not None:
            raise ValueError("select one image provider")
        if arrow_image_index is not None and arrow_dataset_root is None:
            raise ValueError("Arrow images require a configurable dataset root")
        self.images = (
            Zero2CADArrowImageProvider(arrow_image_index, arrow_dataset_root)
            if arrow_image_index is not None
            else Stage2ImageManifest(image_manifest)
            if image_manifest is not None
            else None
        )
        if len(self.entries) != len(manifest["entries"]):
            raise ValueError("duplicate prepared Stage2 identity")

    def conditioning_for(self, identity: tuple[str, str, str, str]) -> dict[str, str]:
        """Get the pre-action X recorded by the offline preparation stage."""
        entry = self.entries[identity]
        conditioning = entry.get("conditioning")
        if not isinstance(conditioning, Mapping):
            raise ValueError("prepared Stage2 entry has no conditioning X")
        text = conditioning.get("text")
        source = conditioning.get("source")
        digest = conditioning.get("sha256")
        if (
            not isinstance(text, str)
            or not text.strip()
            or source
            not in {
                "dataset_annotation",
                "legacy_pointercad_adapter_constant",
                "expanded9k_fixed_constant",
            }
            or digest != hashlib.sha256(text.encode("utf-8")).hexdigest()
        ):
            raise ValueError("prepared Stage2 conditioning provenance is invalid")
        return {"text": text, "source": source}

    def collate_record(self, record, collator):
        """Bind an approved frozen record to its immutable prepared X."""
        supervision = {
            **record.supervision,
            "conditioning": self.conditioning_for(record.identity),
        }
        if collator.stage2_conditioning == "multiview_vlm":
            if self.images is None:
                raise ValueError("multiview Stage2 requires an image manifest")
            supervision["images"] = self.images.images_for(record.identity)
        return collator(supervision)

    def state_for(self, identity: tuple[str, str, str, str], action_index: int):
        entry = self.entries[identity]
        step = next(
            item for item in entry["steps"] if item["action_index"] == action_index
        )
        if self.native_backend == "v2":
            import os

            pid = os.getpid()
            if self._record_cache_pid is not None and self._record_cache_pid != pid:
                self._verified_records.clear()
            if self._record_cache_identity != identity or self._record_cache_pid != pid:
                if self._record_cache is not None:
                    self.cache_stats["record_evictions"] += 1
                    self.cache_stats["owner_evictions"] += self._record_cache.evictions
                    self.cache_stats["owner_cache_hits"] += self._record_cache.hits
                    self.cache_stats["owner_cache_misses"] += self._record_cache.misses
                    self._record_cache.close()
                record_id = hashlib.sha256(
                    json.dumps(list(identity)).encode()
                ).hexdigest()[:20]
                pack = self.native_record_root / "records" / record_id / "record.pack"
                receipt = self._verified_records.get(identity)
                if receipt is not None and receipt != PackedV2Record.fingerprint(pack):
                    raise ValueError(
                        "native V2 pack changed after per-process verification"
                    )
                self._record_cache = PackedV2Record(
                    pack,
                    entry["record_pack_sha256"],
                    cache_bytes=self.record_cache_bytes,
                    verified_stat=receipt,
                )
                if receipt is None:
                    self.cache_stats["pack_hashes"] += 1
                    self.cache_stats["pack_hash_bytes"] += self._record_cache.hash_bytes
                    self.cache_stats["pack_hash_seconds"] += (
                        self._record_cache.hash_seconds
                    )
                    self._verified_records[identity] = self._record_cache.stat_identity
                    if len(self._verified_records) > 64:
                        self._verified_records.popitem(last=False)
                else:
                    self.cache_stats["verified_reuses"] += 1
                    self._verified_records.move_to_end(identity)
                self._record_cache_identity = identity
                self._record_cache_pid = pid
            return self._record_cache.state_for(action_index)
        path = (self.prepared_root / step["path"]).resolve()
        if not path.is_relative_to(self.prepared_root):
            raise ValueError("prepared step path escapes sidecar root")
        return load_prepared_state(path)


def training_action_loss(
    model,
    sequence: Stage2Sequence,
    supervision: Mapping[str, Any],
    action_index: int,
    state,
    prepared_brep,
    *,
    visual_features=None,
    return_details=False,
):
    """Run one causal action and score only its explicitly mapped targets."""
    from .native_v05 import V05, V06, supervision_dispatch

    version = supervision_dispatch(supervision)
    if version in (V05, V06):
        from .training_v05 import training_action_loss_v05, training_action_loss_v06

        loss_fn = (
            training_action_loss_v06 if version == V06 else training_action_loss_v05
        )
        return loss_fn(
            model,
            sequence,
            supervision,
            action_index,
            state,
            prepared_brep,
            visual_features=visual_features,
            return_details=return_details,
        )
    action = next(
        item for item in sequence.action_boundaries if item.action_index == action_index
    )
    device = next(model.parameters()).device
    if sequence.conditioning_end <= 0 or action.start < sequence.conditioning_end:
        raise ValueError("action loss requires a nonempty conditioning X prefix")
    prefix = sequence.input_ids[: sequence.conditioning_end]
    ids = (
        torch.cat((prefix, sequence.input_ids[action.start : action.end]))
        .unsqueeze(0)
        .to(device)
    )
    mask = torch.ones_like(ids)

    def local(position: int) -> int:
        result = position - action.start + sequence.conditioning_end
        if not 0 <= result < ids.shape[1]:
            raise ValueError("target model position is outside its causal action")
        return result

    def feedback_local(position: int) -> int:
        result = position - action.start + sequence.conditioning_end
        if not sequence.conditioning_end <= result <= ids.shape[1]:
            raise ValueError("pointer feedback boundary is outside its causal action")
        return result

    pointer_targets = [
        (index, target)
        for index, target in enumerate(sequence.pointer_positions)
        if target.action_index == action_index
    ]
    specs = []
    for target_index, target in pointer_targets:
        key = target.target_candidate
        if key is None:
            raise ValueError("pointer target has no CandidateKey")
        pointer_type = PointerType("PTR_" + str(key["kind"]))
        source = next(
            item
            for item in supervision["pointer_targets"]
            if item["action_index"] == action_index
            and item["position"] == target.command_position
            and item["target_candidate"] == key
        )
        specs.append(
            {
                "position": local(target.model_position),
                "feedback_position": feedback_local(
                    sequence.feedback_positions[target_index]
                ),
                "pointer_type": pointer_type,
                "target_key": _target_key(key),
                "decoder_substate": source.get("decoder_substate", {}),
            }
        )
    output = model.forward_ragged(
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

    grammar_indices = [
        index
        for index, target in enumerate(sequence.grammar_positions)
        if target.action_index == action_index
    ]
    grammar_logits = (
        torch.stack(
            [
                output.grammar_logits[
                    0, local(sequence.grammar_positions[index].model_position)
                ]
                for index in grammar_indices
            ]
        )
        if grammar_indices
        else None
    )
    grammar_targets = (
        sequence.grammar_targets[grammar_indices].to(device)
        if grammar_indices
        else None
    )

    positives = []
    for (_, target), bank in zip(pointer_targets, output.candidate_banks_by_example[0]):
        positives.append(
            bank.positive_mask((_target_key(target.target_candidate),), device=device)
        )

    scalar_indices = [
        index
        for index, target in enumerate(sequence.scalar_positions)
        if target.action_index == action_index
    ]
    scalar_predictions = (
        torch.stack(
            [
                output.scalar_predictions[
                    0, local(sequence.scalar_positions[index].model_position)
                ]
                for index in scalar_indices
            ]
        )
        if scalar_indices
        else None
    )
    scalar_targets = (
        torch.tensor(
            [sequence.scalar_targets[index] for index in scalar_indices],
            device=device,
            dtype=scalar_predictions.dtype,
        )
        if scalar_indices
        else None
    )

    record_predictions = {}
    record_targets = {}
    for target, source in zip(
        sequence.structured_record_positions, sequence.structured_record_targets
    ):
        if target.action_index != action_index:
            continue
        if (
            source.get("record_type") == "PLANE3"
            and source.get("field") == "mirror_plane"
        ):
            continue
        kind = str(source["record_type"])
        record_predictions.setdefault(kind, []).append(
            output.record_predictions[kind][0, local(target.model_position)]
        )
        record_targets.setdefault(kind, []).append(_record_values(source))
    record_predictions = {
        key: torch.stack(values) for key, values in record_predictions.items()
    }
    record_targets = {
        key: torch.tensor(values, device=device, dtype=record_predictions[key].dtype)
        for key, values in record_targets.items()
    }

    result = model.loss(
        grammar_logits=grammar_logits,
        grammar_targets=grammar_targets,
        pointer_logits=output.pointer_logits_by_example[0],
        pointer_positive=positives,
        scalar_predictions=scalar_predictions,
        scalar_targets=scalar_targets,
        record_predictions=record_predictions,
        record_targets=record_targets,
    )
    pointer_stats = {
        "slots": 0,
        "any_positive_at_1": 0,
        "top3": 0,
        "top5": 0,
        "best_positive_rank_sum": 0,
        "by_type": {},
        "by_bank_bucket": {},
    }
    for spec, logits, positive in zip(
        specs, output.pointer_logits_by_example[0], positives
    ):
        if not logits.numel() or not positive.numel():
            continue
        positive = positive.to(device=logits.device, dtype=torch.bool)
        order = torch.argsort(logits, descending=True)
        positive_indices = torch.nonzero(positive, as_tuple=False).flatten()
        ranks = [
            (order == index).nonzero(as_tuple=False).item() + 1
            for index in positive_indices
        ]
        best = min(ranks)
        ptype = spec["pointer_type"].value.removeprefix("PTR_")
        size = logits.numel()
        bucket = (
            "<=16"
            if size <= 16
            else "17-32"
            if size <= 32
            else "33-64"
            if size <= 64
            else "65-128"
            if size <= 128
            else ">128"
        )
        pointer_stats["slots"] += 1
        pointer_stats["any_positive_at_1"] += best == 1
        pointer_stats["top3"] += best <= 3
        pointer_stats["top5"] += best <= 5
        pointer_stats["best_positive_rank_sum"] += best
        for group, key in (
            (pointer_stats["by_type"], ptype),
            (pointer_stats["by_bank_bucket"], bucket),
        ):
            item = group.setdefault(
                key,
                {
                    "slots": 0,
                    "any_positive_at_1": 0,
                    "top3": 0,
                    "top5": 0,
                    "best_positive_rank_sum": 0,
                },
            )
            item["slots"] += 1
            item["any_positive_at_1"] += best == 1
            item["top3"] += best <= 3
            item["top5"] += best <= 5
            item["best_positive_rank_sum"] += best
    result[1]["pointer_stats"] = pointer_stats

    def regression_stats(prediction, target):
        if prediction is None:
            return {
                "components": 0,
                "absolute_error_sum": 0.0,
                "squared_error_sum": 0.0,
            }
        errors = prediction.detach().float() - target.detach().float()
        return {
            "components": errors.numel(),
            "absolute_error_sum": float(errors.abs().sum()),
            "squared_error_sum": float(errors.square().sum()),
        }

    result[1]["grammar_stats"] = {
        "tokens": len(grammar_indices),
        "correct": int((grammar_logits.argmax(-1) == grammar_targets).sum())
        if grammar_indices
        else 0,
    }
    result[1]["scalar_stats"] = regression_stats(scalar_predictions, scalar_targets)
    result[1]["record_stats"] = {
        kind: regression_stats(prediction, record_targets[kind])
        for kind, prediction in record_predictions.items()
    }
    if return_details:
        details = {
            "grammar": grammar_logits.detach().float().cpu()
            if grammar_logits is not None
            else torch.empty(0),
            "pointer": [
                v.detach().float().cpu() for v in output.pointer_logits_by_example[0]
            ],
            "scalar": output.scalar_predictions[0].detach().float().cpu(),
            "record": {
                k: v[0].detach().float().cpu()
                for k, v in output.record_predictions.items()
            },
            "action_tokens": ids.shape[1],
            "image_grid": sequence.image_grid_thw.tolist(),
            "candidate_keys": [
                [repr(item.external_key) for item in bank]
                for bank in output.candidate_banks_by_example[0]
            ],
        }
        return *result, details
    return result
