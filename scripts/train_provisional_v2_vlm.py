#!/usr/bin/env python3
"""Action-unit provisional V2 VLM trainer; ACP launch remains manual."""

from __future__ import annotations

import argparse
from collections import OrderedDict, Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import resource
import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    PreparedStage2Corpus,
    Stage2QwenCollator,
    frozen_grammar_vocabulary,
    training_action_loss,
)
from models.crs_pointercad.action_order import (
    action_order,
    optimizer_blocks,
    order_digest,
    identity_collate,
)

FROZEN_TEXT = "Construct the CAD model."
BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
BASE_SHARDS = {
    "model-00001-of-00002.safetensors": "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
    "model-00002-of-00002.safetensors": "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4",
}
_STOP = False
_RUN_LOG = None


def request_stop(signum, frame):
    global _STOP
    _STOP = True


def emit(value):
    line = json.dumps(value)
    if _RUN_LOG is not None:
        with _RUN_LOG.open("a") as stream:
            stream.write(line + "\n")
    print(line, flush=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def startup_phase(name):
    started = time.perf_counter()
    rank = int(os.environ.get("RANK", 0))
    emit({"phase": name, "status": "START", "rank": rank})
    yield
    emit(
        {
            "phase": name,
            "status": "PASS",
            "rank": rank,
            "seconds": time.perf_counter() - started,
        }
    )


def identity_sha(path):
    with startup_phase("identity_hash:" + str(path)):
        return sha(path)


class LazyRows:
    """Keep only two supervision JSON records resident per rank."""

    def __init__(self, corpus, paths, operations, capacity=2):
        self.corpus, self.paths, self.operations, self.capacity = (
            corpus,
            paths,
            operations,
            capacity,
        )
        self.cache = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def __getitem__(self, key):
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        if sha(self.corpus / self.paths[key]) != self.expected_hashes[key]:
            raise ValueError("supervision changed after provisional admission")
        record = json.loads((self.corpus / self.paths[key]).read_text())
        record["conditioning"] = {
            "text": FROZEN_TEXT,
            "source": "expanded9k_fixed_constant",
        }
        self.cache[key] = record
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
            self.evictions += 1
        return record

    def values(self):
        for key in self.paths:
            yield self[key]


def load_rows(corpus, provisional):
    import ijson

    index = {}
    with (corpus / "manifest.json").open("rb") as stream:
        for row in ijson.items(stream, "entries.item", use_float=True):
            key = tuple(
                row[k]
                for k in (
                    "dataset",
                    "sample_id",
                    "source_variant_id",
                    "approved_variant_id",
                )
            )
            index[key] = (row["supervision_artifact"], row["feature_kind_sequence"])
    manifest = json.loads((provisional / "provisional_manifest.json").read_text())
    paths, operations = {}, {}
    for entry in manifest["entries"]:
        key = tuple(entry["identity"])
        paths[key], operations[key] = index[key]
    rows = LazyRows(corpus, paths, operations)
    rows.expected_hashes = {
        tuple(entry["identity"]): entry["supervision_sha256"]
        for entry in manifest["entries"]
    }
    return manifest, rows


def process_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def worker_rss_bytes(iterator):
    workers = getattr(iterator, "_workers", ())
    result = {}
    for worker in workers:
        status = Path(f"/proc/{worker.pid}/status")
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    result[str(worker.pid)] = int(line.split()[1]) * 1024
                    break
    return result


def select_eval_actions(manifest, validation_ids, limit):
    if limit <= 0:
        return []
    entries = sorted(
        (
            entry
            for entry in manifest["entries"]
            if tuple(entry["identity"]) in validation_ids
        ),
        key=lambda row: hashlib.sha256(
            json.dumps(row["identity"]).encode()
        ).hexdigest(),
    )
    selected = []
    for index, entry in enumerate(entries):
        action = int(
            hashlib.sha256(f"{index}:{entry['record_id']}".encode()).hexdigest(), 16
        ) % len(entry["steps"])
        selected.append((tuple(entry["identity"]), action))
        if len(selected) == limit:
            break
    return selected


def representative_entries(entries, rows, limit):
    """Greedy rare-operation/target/length coverage, then deterministic hash fill."""
    ordered = sorted(
        entries,
        key=lambda row: hashlib.sha256(
            json.dumps(row["identity"]).encode()
        ).hexdigest(),
    )
    features = {}
    frequency = Counter()
    for entry in ordered:
        key = tuple(entry["identity"])
        kinds = {"op:" + op for op in rows.operations[key]}
        kinds.update(
            "ptr:" + bank["kind"] for bank in entry.get("model_candidate_banks", ())
        )
        kinds.add(
            "length:"
            + (
                "short"
                if len(entry["steps"]) <= 10
                else "medium"
                if len(entry["steps"]) <= 30
                else "long"
            )
        )
        features[key] = kinds
        frequency.update(kinds)
    selected, covered = [], set()
    while len(selected) < min(limit, len(ordered)):
        best = max(
            ordered,
            key=lambda entry: sum(
                1 / frequency[kind]
                for kind in features[tuple(entry["identity"])] - covered
            ),
        )
        gain = features[tuple(best["identity"])] - covered
        if not gain:
            selected.extend(ordered[: limit - len(selected)])
            break
        selected.append(best)
        covered.update(gain)
        ordered.remove(best)
    return selected


def evaluate(model, corpus, rows, collator, examples):
    if not examples:
        return None
    model.eval()
    totals = {
        "actions": 0,
        "loss_sum": 0.0,
        "grammar_tokens": 0,
        "grammar_correct": 0,
        "pointer_slots": 0,
        "pointer_top1": 0,
        "pointer_top3": 0,
        "scalar_components": 0,
        "scalar_absolute_error_sum": 0.0,
        "record_components": 0,
        "record_absolute_error_sum": 0.0,
        "operations": Counter(),
        "record_types": Counter(),
        "pointer_types": Counter(),
        "per_action": [],
    }
    cached_key, sequence, visual = None, None, None
    with torch.no_grad():
        for key, action in examples:
            if key != cached_key:
                sequence = collator(
                    {**rows[key], "images": corpus.images.images_for(key)}
                )
                visual = model.encode_visual(
                    sequence.pixel_values, sequence.image_grid_thw
                )
                cached_key = key
            state, brep = corpus.state_for(key, action)
            loss, metrics = training_action_loss(
                model, sequence, rows[key], action, state, brep, visual_features=visual
            )
            totals["actions"] += 1
            totals["loss_sum"] += float(loss)
            totals["operations"][rows.operations[key][action]] += 1
            totals["per_action"].append(
                {
                    "id": [list(key), action],
                    "operation": rows.operations[key][action],
                    "loss": float(loss),
                    "grammar_tokens": metrics["grammar_stats"]["tokens"],
                    "pointer_slots": metrics["pointer_stats"]["slots"],
                    "scalar_components": metrics["scalar_stats"]["components"],
                    "record_components": sum(
                        item["components"] for item in metrics["record_stats"].values()
                    ),
                }
            )
            totals["grammar_tokens"] += metrics["grammar_stats"]["tokens"]
            totals["grammar_correct"] += metrics["grammar_stats"]["correct"]
            pointer = metrics["pointer_stats"]
            totals["pointer_slots"] += pointer["slots"]
            totals["pointer_top1"] += pointer["any_positive_at_1"]
            totals["pointer_top3"] += pointer["top3"]
            totals["pointer_types"].update(
                {kind: item["slots"] for kind, item in pointer["by_type"].items()}
            )
            scalar = metrics["scalar_stats"]
            totals["scalar_components"] += scalar["components"]
            totals["scalar_absolute_error_sum"] += scalar["absolute_error_sum"]
            for kind, record in metrics["record_stats"].items():
                totals["record_types"][kind] += 1
                totals["record_components"] += record["components"]
                totals["record_absolute_error_sum"] += record["absolute_error_sum"]
    model.train()
    return {
        **totals,
        "operations": dict(totals["operations"]),
        "record_types": dict(totals["record_types"]),
        "pointer_types": dict(totals["pointer_types"]),
        "mean_action_loss": totals["loss_sum"] / totals["actions"],
        "grammar_accuracy": totals["grammar_correct"]
        / max(1, totals["grammar_tokens"]),
        "pointer_top1_rate": totals["pointer_top1"] / max(1, totals["pointer_slots"]),
        "scalar_mae": totals["scalar_absolute_error_sum"]
        / max(1, totals["scalar_components"]),
        "record_mae": totals["record_absolute_error_sum"]
        / max(1, totals["record_components"]),
    }


def identity_metadata(args, grammar, model):
    ordered = [key for key, _ in sorted(grammar.items(), key=lambda x: x[1])]
    weights = {
        name: list(p.shape) for name, p in model.named_parameters() if p.requires_grad
    }
    shards = {name: identity_sha(args.model / name) for name in BASE_SHARDS}
    if shards != BASE_SHARDS:
        raise ValueError("local Qwen shards differ from pinned backbone audit")
    provisional = json.loads(
        (args.provisional / "provisional_manifest.json").read_text()
    )
    if provisional["image_index_sha256"] != sha(args.image_index) or provisional[
        "image_certification_sha256"
    ] != sha(args.image_certification):
        raise ValueError("provisional image identity changed")
    if provisional.get("image_arrow_shards_sha256"):
        actual_shards = {
            name: identity_sha(args.arrow_root / "test" / name)
            for name in provisional["image_arrow_shards_sha256"]
        }
        if actual_shards != provisional["image_arrow_shards_sha256"]:
            raise ValueError("upstream eight-view Arrow shards changed")
    return {
        "base_revision": BASE_REVISION,
        "base_shards": shards,
        "processor_config_sha256": {
            name: sha(args.model / name)
            for name in (
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
                "chat_template.json",
                "tokenizer.json",
                "merges.txt",
                "vocab.json",
            )
            if (args.model / name).exists()
        },
        "grammar_classes": ordered,
        "trainable_shapes": weights,
        "trainable_dtypes": {
            name: str(p.dtype)
            for name, p in model.named_parameters()
            if p.requires_grad
        },
        "frozen_manifest_sha256": provisional["frozen_manifest_sha256"],
        "image_arrow_shards_sha256": provisional.get("image_arrow_shards_sha256"),
        "v2_manifest_sha256": sha(args.provisional / "provisional_manifest.json"),
        "split_sha256": sha(args.provisional / "split_manifest.json"),
        "image_index_sha256": sha(args.image_index),
        "image_certification_sha256": sha(args.image_certification),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "accumulation": args.accumulation,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_actions": args.max_actions,
        "limit_records": args.limit_records,
        "workers": args.workers,
        "checkpoint_every": args.checkpoint_every,
        "model_config_sha256": sha(args.model / "config.json"),
        "image_manifest_identity": sha(args.image_index),
        "source_sha256": {
            name: sha(Path(__file__).resolve().parents[1] / name)
            for name in (
                "scripts/train_provisional_v2_vlm.py",
                "models/crs_pointercad/model.py",
                "models/crs_pointercad/training.py",
                "models/crs_pointercad/sequence.py",
                "models/crs_pointercad/encoders.py",
                "models/crs_pointercad/brep_bridge.py",
                "models/crs_pointercad/action_order.py",
            )
        },
        "optimizer": "AdamW(default betas/decay)",
        "scheduler": "CosineAnnealingLR",
        "microbatch_size": 1,
        "dtype": "bf16",
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    metadata,
    epoch,
    cursor,
    global_step,
    order_hash,
    consumed_hash,
    rng_states,
):
    state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in metadata["trainable_shapes"] or not name.startswith("base_model.")
    }
    value = {
        "format": metadata.get(
            "checkpoint_format", "stage2-vlm-v2-provisional-checkpoint-v1"
        ),
        "model": state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metadata": metadata,
        "epoch": epoch,
        "cursor": cursor,
        "global_step": global_step,
        "order_hash": order_hash,
        "consumed_hash": consumed_hash,
        "rng_by_rank": rng_states,
        "saved_model_dtypes": {
            name: str(tensor.dtype) for name, tensor in state.items()
        },
    }
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def resume(path, model, optimizer, scheduler, metadata, expected_order, rank):
    value = torch.load(path, map_location="cpu", weights_only=False)
    if (
        value.get("format")
        != metadata.get("checkpoint_format", "stage2-vlm-v2-provisional-checkpoint-v1")
        or value["metadata"] != metadata
    ):
        raise ValueError("checkpoint identity mismatch")
    if value["order_hash"] != order_digest(expected_order):
        raise ValueError("checkpoint data order mismatch")
    cursor = value["cursor"]
    block = metadata["accumulation"] * metadata["world_size"]
    if not 0 <= cursor <= len(expected_order) or (
        cursor != len(expected_order) and cursor % block
    ):
        raise ValueError("checkpoint cursor is not an optimizer boundary")
    if value.get("consumed_hash") != order_digest(expected_order[:cursor]):
        raise ValueError("checkpoint logically consumed action IDs mismatch")
    expected_state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name in metadata["trainable_shapes"] or not name.startswith("base_model.")
    }
    if set(value["model"]) != set(expected_state) or any(
        tuple(value["model"][name].shape) != tuple(tensor.shape)
        or str(value["model"][name].dtype) != value["saved_model_dtypes"].get(name)
        or value["model"][name].dtype != tensor.dtype
        for name, tensor in expected_state.items()
    ):
        raise ValueError("checkpoint parameter/buffer contract mismatch")
    incompatible = model.load_state_dict(value["model"], strict=False)
    if incompatible.unexpected_keys or set(metadata["trainable_shapes"]) & set(
        incompatible.missing_keys
    ):
        raise ValueError("checkpoint trainable key mismatch")
    # UV-Net BatchNorm buffers depend on rank-local action geometry. Restore
    # each rank's buffers instead of applying rank 0 statistics everywhere.
    rank_buffers = value["rng_by_rank"][rank].get("buffers")
    if rank_buffers is None:
        raise ValueError("checkpoint lacks rank-local buffer restoration")
    buffers = dict(model.named_buffers())
    expected_buffers = {name for name in buffers if not name.startswith("base_model.")}
    if set(rank_buffers) != expected_buffers:
        raise ValueError("checkpoint rank-local buffer names differ")
    with torch.no_grad():
        for name, tensor in rank_buffers.items():
            if (
                tensor.shape != buffers[name].shape
                or tensor.dtype != buffers[name].dtype
            ):
                raise ValueError("checkpoint rank-local buffer shape/dtype differs")
            buffers[name].copy_(tensor.to(buffers[name].device))
    optimizer.load_state_dict(value["optimizer"])
    scheduler.load_state_dict(value["scheduler"])
    rng = value["rng_by_rank"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    return value["epoch"], value["cursor"], value["global_step"]


def checkpoint(
    path, model, optimizer, scheduler, metadata, epoch, cursor, step, order, rank, world
):
    local = {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "buffers": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.named_buffers()
            if not name.startswith("base_model.")
        },
    }
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank == 0:
        save_checkpoint(
            path,
            model,
            optimizer,
            scheduler,
            metadata,
            epoch,
            cursor,
            step,
            order_digest(order),
            order_digest(order[:cursor]),
            states,
        )
    if world > 1:
        dist.barrier()


def main():
    global _RUN_LOG
    p = argparse.ArgumentParser()
    for name in (
        "corpus",
        "provisional",
        "image-index",
        "arrow-root",
        "model",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--image-certification",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261012)
    p.add_argument("--max-actions", type=int)
    p.add_argument("--limit-records", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--eval-actions", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--max-steps", type=int)
    p.add_argument(
        "--stop-after-step",
        type=int,
        help="Invocation-only orderly interruption at an optimizer boundary",
    )
    p.add_argument("--max-wall-seconds", type=float)
    p.add_argument("--resume", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    if (
        args.accumulation < 1
        or args.epochs < 1
        or args.workers < 0
        or args.checkpoint_every < 1
        or args.eval_every < 1
    ):
        raise ValueError("invalid training budget")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    with startup_phase("load_manifest_index"):
        manifest, rows = load_rows(args.corpus, args.provisional)
    split = json.loads((args.provisional / "split_manifest.json").read_text())
    train_ids = {tuple(x) for x in split["train"]}
    validation_ids = {tuple(x) for x in split["validation"]}
    if train_ids & validation_ids or train_ids | validation_ids != set(rows.paths):
        raise ValueError("split does not partition admitted records")
    entries = [
        row for row in manifest["entries"] if tuple(row["identity"]) in train_ids
    ]
    if args.limit_records:
        entries = representative_entries(entries, rows, args.limit_records)
    if not entries:
        raise ValueError("no admitted train actions")
    selected_ids = {tuple(entry["identity"]) for entry in entries}
    coverage = {
        "operations": Counter(),
        "pointer": Counter(),
        "scalar": Counter(),
        "record": Counter(),
    }
    if rank == 0:
        for key in selected_ids:
            coverage["operations"].update(rows.operations[key])

        def train_supervisions():
            for index, key in enumerate(sorted(train_ids), 1):
                supervision = rows[key]
                if key in selected_ids:
                    coverage["pointer"].update(
                        target["ref_kind"] for target in supervision["pointer_targets"]
                    )
                    coverage["scalar"].update(
                        target["parameter_kind"]
                        for target in supervision["parameter_targets"]
                    )
                    coverage["record"].update(
                        target["record_type"]
                        for target in supervision["structured_record_targets"]
                        if not (
                            target["record_type"] == "PLANE3"
                            and target.get("field") == "mirror_plane"
                        )
                    )
                yield supervision
                if index % 500 == 0 or index == len(train_ids):
                    emit(
                        {
                            "phase": "grammar_scan",
                            "records": index,
                            "total_records": len(train_ids),
                        }
                    )

        with startup_phase("grammar_scan"):
            grammar = frozen_grammar_vocabulary(train_supervisions())
    else:
        grammar = None
    if world > 1:
        message = [grammar]
        dist.broadcast_object_list(message, src=0)
        grammar = message[0]
    order = action_order(entries, 0, args.seed)
    if args.max_actions:
        order = order[: args.max_actions]
    eval_examples = select_eval_actions(manifest, validation_ids, args.eval_actions)
    if rank == 0:
        print(
            json.dumps(
                {
                    "supervised_action_examples_epoch0": len(order),
                    "optimizer_steps_epoch0": math.ceil(
                        len(order) / (world * args.accumulation)
                    ),
                    "microbatch_per_gpu": 1,
                    "accumulation": args.accumulation,
                    "world_size": world,
                    "train_records": len(entries),
                    "validation_records": len(validation_ids),
                    "heldout_actions": len(eval_examples),
                    "order_hash": order_digest(order),
                }
            ),
            flush=True,
        )
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("real VLM training requires CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        _RUN_LOG = args.output / "metrics.jsonl"
    run_data_text = None
    if rank == 0:
        run_data = {
            "train_record_identities": sorted(entry["identity"] for entry in entries),
            "heldout_action_ids": [
                [list(key), action] for key, action in eval_examples
            ],
            "split_sha256": sha(args.provisional / "split_manifest.json"),
            "coverage": {name: dict(counts) for name, counts in coverage.items()},
            "admitted_supervised_action_examples_per_epoch": len(order),
            "optimizer_steps_per_epoch": math.ceil(
                len(order) / (world * args.accumulation)
            ),
        }
        run_data_text = json.dumps(run_data, sort_keys=True, separators=(",", ":"))
        path = args.output / "run_data.json"
        if path.exists() and path.read_text() != run_data_text:
            raise ValueError("output directory belongs to a different pilot selection")
        if not path.exists():
            with path.open("x") as stream:
                stream.write(run_data_text)
    if world > 1:
        message = [run_data_text]
        dist.broadcast_object_list(message, src=0)
        run_data_text = message[0]
    with startup_phase("processor_load"):
        processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=True, use_fast=False
        )
    collator = Stage2QwenCollator(
        processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
    )
    with startup_phase("model_load"):
        model = CRSExpandedPointerCAD(
            qwen_model=str(args.model),
            dtype="bf16",
            use_lora=True,
            lora_rank=8,
            hidden_dim=2048,
            pointer_dim=128,
            grammar_vocab_size=max(1, len(grammar)),
            registry_context_mode="TYPE_POOLED",
            use_native_brep=True,
        ).to(torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs * math.ceil(len(order) / (world * args.accumulation))),
    )
    if rank == 0:
        metadata = identity_metadata(args, grammar, model)
        metadata["selected_train_sha256"] = order_digest(
            action_order(entries, 0, args.seed)
        )
        metadata["heldout_action_sha256"] = order_digest(eval_examples)
        metadata["eval_actions"] = args.eval_actions
        metadata["eval_every"] = args.eval_every
        metadata["max_steps"] = args.max_steps
        metadata["max_wall_seconds"] = args.max_wall_seconds
        metadata["run_data_sha256"] = hashlib.sha256(run_data_text.encode()).hexdigest()
    else:
        metadata = None
    if world > 1:
        message = [metadata]
        dist.broadcast_object_list(message, src=0)
        metadata = message[0]
    local_trainable = {
        name: list(parameter.shape)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    local_dtypes = {
        name: str(parameter.dtype)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if (
        local_trainable != metadata["trainable_shapes"]
        or local_dtypes != metadata["trainable_dtypes"]
    ):
        raise ValueError("rank-local trainable tensor contract differs from rank 0")
    corpus = PreparedStage2Corpus(
        args.corpus,
        args.provisional,
        arrow_image_index=args.image_index,
        arrow_dataset_root=args.arrow_root,
        native_backend="v2",
    )
    epoch, cursor, step = 0, 0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_epoch = int(saved["epoch"])
        resume_order = action_order(
            entries, min(resume_epoch, args.epochs - 1), args.seed
        )
        if args.max_actions:
            resume_order = resume_order[: args.max_actions]
        epoch, cursor, step = resume(
            args.resume, model, optimizer, scheduler, metadata, resume_order, rank
        )
        del saved
    else:
        # Rank-local training RNG starts after identical model initialization.
        random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
    cached_key, cached_sequence, cached_visual = None, None, None
    started_run = time.perf_counter()
    if eval_examples and rank == 0 and step == 0:
        emit(
            {
                "stage": "heldout_before",
                "global_step": step,
                "metrics": evaluate(model, corpus, rows, collator, eval_examples),
            }
        )
    if world > 1:
        dist.barrier()
    last_eval_step = -1
    last_eval_metrics = None
    for epoch_index in range(epoch, args.epochs):
        current = action_order(entries, epoch_index, args.seed)
        if args.max_actions:
            current = current[: args.max_actions]
        model.train()
        # Workers prefetch IDs only. All pack and image I/O occurs in the rank process;
        # checkpoint cursor comes from the consumed batch, never the DataLoader iterator.
        start_cursor = cursor if epoch_index == epoch else 0
        pending = list(
            optimizer_blocks(current, args.accumulation, world, start_cursor)
        )
        loader_rng = torch.Generator().manual_seed(
            args.seed + 1000003 * epoch_index + rank
        )
        loader = DataLoader(
            pending,
            batch_size=None,
            num_workers=args.workers,
            prefetch_factor=1 if args.workers else None,
            collate_fn=identity_collate,
            multiprocessing_context="spawn" if args.workers else None,
            generator=loader_rng,
        )
        iterator = iter(loader)
        for block, next_cursor in iterator:
            examples = block[rank::world]
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            losses = []
            for key, action in examples:
                if key != cached_key:
                    supervision = {**rows[key], "images": corpus.images.images_for(key)}
                    cached_sequence = collator(supervision)
                    cached_visual = model.encode_visual(
                        cached_sequence.pixel_values, cached_sequence.image_grid_thw
                    )
                    cached_key = key
                else:
                    supervision = rows[key]
                sequence = cached_sequence
                state, brep = corpus.state_for(key, action)
                loss, metrics = training_action_loss(
                    model,
                    sequence,
                    supervision,
                    action,
                    state,
                    brep,
                    visual_features=cached_visual,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite action loss")
                (loss * (world / len(block))).backward()
                losses.append(float(loss.detach()))
            if world > 1:
                trainable = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                present = torch.tensor(
                    [parameter.grad is not None for parameter in trainable],
                    device=next(model.parameters()).device,
                    dtype=torch.int32,
                )
                dist.all_reduce(present, op=dist.ReduceOp.MAX)
                for active, parameter in zip(present.tolist(), trainable):
                    if not active:
                        continue
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                    parameter.grad.div_(world)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            step += 1
            torch.cuda.synchronize()
            cursor = next_cursor
            if rank == 0:
                emit(
                    {
                        "epoch": epoch_index,
                        "global_step": step,
                        "cursor": cursor,
                        "actions_global": len(block),
                        "actions_rank0": len(examples),
                        "mean_rank0_loss": sum(losses) / len(losses)
                        if losses
                        else None,
                        "consumed_hash": order_digest(current[:cursor]),
                        "action_ids_rank0": [
                            [list(key), action] for key, action in examples
                        ],
                        "action_ids_global": [
                            [list(key), action] for key, action in block
                        ],
                        "actions_per_second_global": len(block)
                        / (time.perf_counter() - started),
                        "optimizer_step_seconds": time.perf_counter() - started,
                        "run_elapsed_seconds": time.perf_counter() - started_run,
                        "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
                        "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
                        "rank0_peak_rss_bytes": process_rss_bytes(),
                        "worker_rss_bytes": worker_rss_bytes(iterator),
                        "owner_cache_bytes": corpus._record_cache.owner_bytes
                        if corpus._record_cache
                        else 0,
                        "owner_cache_hits": corpus._record_cache.hits
                        if corpus._record_cache
                        else 0,
                        "owner_cache_misses": corpus._record_cache.misses
                        if corpus._record_cache
                        else 0,
                        "owner_cache_evictions": corpus._record_cache.evictions
                        if corpus._record_cache
                        else 0,
                        "cache_stats": corpus.cache_stats,
                        "supervision_cache": {
                            "hits": rows.hits,
                            "misses": rows.misses,
                            "evictions": rows.evictions,
                            "resident": len(rows.cache),
                        },
                    }
                )
            if step % args.checkpoint_every == 0:
                checkpoint(
                    args.output / f"step-{step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    metadata,
                    epoch_index,
                    cursor,
                    step,
                    current,
                    rank,
                    world,
                )
            if eval_examples and step % args.eval_every == 0:
                if rank == 0:
                    last_eval_metrics = evaluate(
                        model, corpus, rows, collator, eval_examples
                    )
                    last_eval_step = step
                    emit(
                        {
                            "stage": "heldout_after",
                            "global_step": step,
                            "metrics": last_eval_metrics,
                        }
                    )
                    cached_key = None
                if world > 1:
                    dist.barrier()
            stopping = bool(
                _STOP
                or (args.stop_after_step and step >= args.stop_after_step)
                or (args.max_steps and step >= args.max_steps)
                or (
                    args.max_wall_seconds
                    and time.perf_counter() - started_run >= args.max_wall_seconds
                )
            )
            if world > 1:
                flag = torch.tensor(
                    int(stopping), device=next(model.parameters()).device
                )
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stopping = bool(flag.item())
            if stopping:
                if eval_examples and rank == 0:
                    final_metrics = (
                        last_eval_metrics
                        if last_eval_step == step
                        else evaluate(model, corpus, rows, collator, eval_examples)
                    )
                    emit(
                        {
                            "stage": "heldout_final",
                            "global_step": step,
                            "metrics": final_metrics,
                        }
                    )
                if world > 1:
                    dist.barrier()
                checkpoint(
                    args.output / f"stop-{step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    metadata,
                    epoch_index,
                    cursor,
                    step,
                    current,
                    rank,
                    world,
                )
                if world > 1:
                    dist.destroy_process_group()
                return
            # The next cursor advances only after the optimizer step and checkpoint decision.
        cursor = 0
        next_order = (
            action_order(entries, epoch_index + 1, args.seed)
            if epoch_index + 1 < args.epochs
            else current
        )
        if args.max_actions:
            next_order = next_order[: args.max_actions]
        checkpoint(
            args.output / f"epoch-{epoch_index + 1:03d}.pt",
            model,
            optimizer,
            scheduler,
            metadata,
            epoch_index + 1,
            0,
            step,
            next_order,
            rank,
            world,
        )
    if eval_examples and rank == 0:
        final_metrics = (
            last_eval_metrics
            if last_eval_step == step
            else evaluate(model, corpus, rows, collator, eval_examples)
        )
        emit({"stage": "heldout_final", "global_step": step, "metrics": final_metrics})
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "--certified-release" in sys.argv:
        from train_pointer_v05_vlm import main as certified_main

        certified_main()
    else:
        main()
