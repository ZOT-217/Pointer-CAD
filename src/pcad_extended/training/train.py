"""Final v1.1 action DDP; mechanics reused from train_unified_v1.py."""

import argparse
import json
import math
import random
import signal
import os
import subprocess
import time
from pathlib import Path
from cad_mllm_workspace_paths import local_path, relocate_paths

import numpy as np
import torch
from pcad_extended import VERSION, CONTRACT
from pcad_extended.networks.model import build_model
from pcad_extended.representation.grammar import TOKEN_ID, VOCABULARY
from pcad_extended.networks.checkpoint import inference_payload, load_model_state
from pcad_extended.training.data import FinalRelease, Actions
from pcad_extended.training.monitor import LiveMonitor
from pcad_extended.training.validation_metrics import (
    ValidationMetrics,
    module_gradients,
)
from pcad_extended.training.sampling import (
    action_blocks,
    smoke_pairs,
    record_action_order,
    fixed_validation_actions,
    SAMPLER,
)
from pcad_extended.training.nonfinite import ActionRecovery, require_finite_parameters
from pcad_extended.training.performance import (
    ActionLossModule,
    action_size,
    fast_path_status,
)
from pcad_extended.training.batching import ActionBatchPolicy, action_optimizer_update
from pcad_extended.training.distributed import (
    Distributed,
    rng_state,
    restore_rng,
    audit_gradients,
)
from cad_backbones.qwen35 import load_processor


def checked_training_release(c):
    release = FinalRelease(
        c["release_root"], c["training_indexes"], use_point=bool(c.get("point_weights"))
    )
    for split in ("train", "val"):
        if not release.rows[split]:
            raise ValueError("empty_training_split:" + split)
    smoke_pairs(
        release.rows["train"], json.loads(Path(c["smoke_selection"]).read_text())
    )
    return release


def validate_config(c):
    world = c.get("world_size")
    if type(world) is not int or world not in (1, 2, 4):
        raise ValueError("final_configuration_mismatch:world_size")
    locked = {
        "contract": CONTRACT,
        "format": VERSION,
        "micro_batch": 1,
        "grad_accumulation": 16 // world,
        "global_actions_per_update": 16,
        "epochs": 3,
        "max_action_tokens": 20992,
        "lora_learning_rate": 1e-5,
        "learning_rate": 1e-4,
        "save_every": 500,
        "validation_every": 500,
        "vocabulary_size": 1120,
    }
    for key, value in locked.items():
        if c.get(key) != value:
            raise ValueError("final_configuration_mismatch:" + key)
    if (
        c.get("performance_revision") != "record-cache-batch2-20261108"
        or c.get("sampler") != SAMPLER
    ):
        raise ValueError("optimized_sampler_and_config_required")
    ActionBatchPolicy(
        c["batch_actions"], c["batch_max_padded_tokens"], c["batch_max_native_entities"]
    )
    if (
        c["batch_actions"] != 2
        or not c.get("cache_frozen_conditioning")
        or not c.get("native_bf16")
        or not c.get("require_fast_path")
    ):
        raise ValueError("optimized_execution_required")
    if c.get("training_metrics") != "loss":
        raise ValueError("loss_only_training_metrics_required")
    if (
        c.get("validation_sample_actions") != 256
        or c.get("full_validation") != "each_epoch"
    ):
        raise ValueError("fixed_monitor_plus_full_epoch_validation_required")
    interval = c.get("full_validation_every", 0)
    if type(interval) is not int or interval < 0 or interval % c["validation_every"]:
        raise ValueError("full_validation_every must be a multiple of validation_every")
    if len(VOCABULARY) != 1120:
        raise ValueError("code_vocabulary_mismatch")
    if c.get("require_local_assets"):
        for name in ("CAD_MLLM_AOSS_MIRROR", "CAD_MLLM_LOCAL_ASSET_MAP"):
            value = os.environ.get(name)
            if (
                not value
                or not Path(value).is_absolute()
                or not Path(value).is_relative_to("/mnt/afs")
            ):
                raise ValueError("AFS_only_training_requires:" + name)
        if not Path(os.environ["CAD_MLLM_LOCAL_ASSET_MAP"]).is_file():
            raise ValueError("AFS_asset_map_missing")


def parameter_group(name):
    if "lora_" in name:
        return "lora"
    if name.startswith("point_conditioner.feature_projector."):
        return "point_feature"
    if name.startswith("point_conditioner.coordinate_projector."):
        return "point_geometry"
    return "task"


def gradient_groups(model):
    # Smoke only. One host transfer per group, not per parameter.
    result = {k: [] for k in ("lora", "point_feature", "point_geometry", "task")}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            result[parameter_group(name)].append(p.grad.float().square().sum())
    return {
        k: float(torch.stack(v).sum().sqrt()) if v else 0.0 for k, v in result.items()
    }


@torch.no_grad()
def validate(model, corpus, d, *, actions=None, on_skip=None):
    # Canonical validation only, full teacher-forced pass; no OCC/free rollout.
    saved_rng = rng_state(d.device)
    scope = "full" if actions is None else "fixed_monitor"
    actions = corpus.actions if actions is None else actions
    started = time.monotonic()
    model.eval()
    sums = [0.0] * 8
    # Numerator/denominator pairs, reduced across ranks before division.
    groups = {
        name: [0.0, 0.0]
        for name in (
            "action_name_accuracy",
            "post_body_nonterminal_accuracy",
            "true_end_recall",
            "premature_end_rate",
            "eligible_depth_loss",
        )
    }
    diagnostics = ValidationMetrics()
    skipped = 0
    try:
        for ri, ai in actions[d.rank :: d.world]:
            item, _ = corpus.item(ri, ai)
            loss, m = model(*item)
            if not torch.isfinite(loss):
                require_finite_parameters(model)
                skipped += 1
                if on_skip:
                    on_skip(ri, ai, "nonfinite_validation_loss")
                continue
            values = [
                float(loss),
                float(m["value_loss"]),
                float(m["pointer_loss"]),
                1,
                m["token_correct"],
                m["token_count"],
                m["pointer_correct"],
                m["pointer_events"],
            ]
            sums = [a + b for a, b in zip(sums, values)]
            _, payload, snapshot, _ = item
            diagnostics.add(payload["value_ids"], bool(snapshot["active_bodies"]), m)
            target = payload["value_ids"][0]
            pred = m["first_prediction"]
            end = TOKEN_ID["<em>"]
            observations = (
                (True, pred == target),
                (target != end and bool(snapshot["active_bodies"]), pred == target),
                (target == end, pred == end),
                (target != end, pred == end),
                (m["depth_eligible"], m["depth_loss"]),
            )
            for pair, (eligible, value) in zip(
                groups.values(), observations, strict=True
            ):
                if eligible:
                    pair[0] += float(value)
                    pair[1] += 1
    except Exception as exc:
        error = repr(exc)
    else:
        error = None
    finally:
        model.train()
        restore_rng(saved_rng, d.device)
    errors = d.gather(error)
    if any(errors):
        raise RuntimeError("validation_failed:" + str(errors))
    sums = d.sum(sums)
    reduced = iter(d.sum([v for pair in groups.values() for v in pair]))
    breakdown = {}
    for name in groups:
        total, count = next(reduced), int(next(reduced))
        breakdown[name] = {
            "sum": total,
            "count": count,
            "mean": total / count if count else None,
        }
    breakdown.update(diagnostics.reduce(d))
    skipped = int(d.sum([skipped])[0])
    if not sums[3]:
        raise FloatingPointError("nonfinite validation: no usable actions")
    return {
        "kind": "teacher_forced_validation",
        "breakdown": breakdown,
        "scope": scope,
        "actions": int(sums[3]),
        "scheduled_actions": len(actions),
        "skipped": skipped,
        "loss": sums[0] / sums[3],
        "value_loss": sums[1] / sums[3],
        "pointer_loss": sums[2] / sums[3],
        "token_correct": int(sums[4]),
        "token_count": int(sums[5]),
        "pointer_correct": int(sums[6]),
        "pointer_events": int(sums[7]),
        "records": len({ri for ri, _ in actions}),
        "value_accuracy": sums[4] / sums[5] if sums[5] else None,
        "pointer_positive_accuracy": sums[6] / sums[7] if sums[7] else None,
        "execution_success": None,
        "geometry_iou": None,
        "seconds": time.monotonic() - started,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--benchmark-updates",
        type=int,
        default=0,
        help="Isolated bounded benchmark; never a formal-training time limit",
    )
    p.add_argument(
        "--stop-after-update",
        type=int,
        default=0,
        help="Stop at an absolute training update and write a resumable checkpoint",
    )
    a = p.parse_args()
    a.config = Path(local_path(a.config))
    a.output = Path(local_path(a.output))
    if a.resume is not None:
        a.resume = Path(local_path(a.resume))
    c = relocate_paths(json.loads(a.config.read_text()))
    validate_config(c)
    if (a.smoke or a.benchmark_updates) and a.resume:
        raise ValueError("smoke_or_benchmark_is_fresh_only")
    if a.benchmark_updates < 0 or (a.smoke and a.benchmark_updates):
        raise ValueError("invalid_benchmark")
    if a.stop_after_update < 0 or (
        a.stop_after_update and (a.smoke or a.benchmark_updates)
    ):
        p.error("--stop-after-update applies only to formal training")
    d = Distributed()
    log = None
    dashboard = None
    last_item = None
    try:
        if d.world != c["world_size"]:
            raise ValueError(f"expected {c['world_size']} GPU processes, got {d.world}")

        def prepare():
            if not a.resume and (a.output / "launch.json").exists():
                raise FileExistsError("fresh_output_required")
            if not a.resume and any(a.output.glob("step-*.pt")):
                raise FileExistsError("existing_checkpoints_require_resume")
            a.output.mkdir(parents=True, exist_ok=True)

        d.on_zero(prepare)
        release = d.checked(lambda: checked_training_release(c))

        def code_identity():
            revision = os.environ.get("PCAD_CODE_COMMIT")
            if not revision:
                receipt = Path(__file__).resolve().parents[3] / "code-revision.txt"
                revision = (
                    receipt.read_text().strip()
                    if receipt.exists()
                    else subprocess.check_output(
                        ["git", "rev-parse", "HEAD"],
                        cwd=Path(__file__).resolve().parents[3],
                        text=True,
                    ).strip()
                )
            if len(revision) != 40 or any(
                x not in "0123456789abcdef" for x in revision
            ):
                raise ValueError("exact_code_commit_required")
            return revision

        code_commit = d.checked(code_identity)
        from cadquery2crs.pipeline.producer import producer_identity

        producer = d.checked(lambda: producer_identity(model=True))
        torch.manual_seed(c["seed"])
        np.random.seed(c["seed"])
        random.seed(c["seed"])
        saved = (
            d.checked(
                lambda: torch.load(
                    a.resume, map_location="cpu", weights_only=False, mmap=True
                )
            )
            if a.resume
            else None
        )
        if saved:
            if saved.get("producer") != producer:
                raise ValueError("resume_producer_mismatch_requires_fresh_run")
            if (
                saved["training"]["data_fingerprint"] != release.fingerprint
                or saved["training"]["world"] != d.world
                or saved["training"]["smoke"]
                or saved["training"].get("benchmark", False)
            ):
                raise ValueError("resume_data_world_or_smoke_mismatch")
            if saved["training"].get("sampler") != SAMPLER:
                raise ValueError("resume_sampler_mismatch_requires_fresh_run")
            # Relocation of model/data paths is allowed; all numerical settings are fixed.
            ignored = {
                "model",
                "point_weights",
                "release_root",
                "canonical_indexes",
                "training_indexes",
                "train_index",
                "val_index",
                "test_index",
                "smoke_selection",
                "aoss_handoff",
            }
            if {k: v for k, v in c.items() if k not in ignored} != {
                k: v for k, v in saved["config"].items() if k not in ignored
            }:
                raise ValueError("resume_configuration_mismatch")
        runtime = d.checked(lambda: fast_path_status(required=c["require_fast_path"]))
        model = d.checked(
            lambda: build_model(
                c["model"],
                d.device,
                point_weights=c.get("point_weights"),
                native_bf16=c["native_bf16"],
                action_history=c.get("action_history", False),
                entity_prefix=c.get("entity_prefix", False),
                depth_weight=c.get("depth_weight", 0.0),
                require_fast_path=c["require_fast_path"],
            )
        )
        model.pointer_weight = c["lambda_pointer"]
        if saved:
            load_model_state(model, saved)
        model.train()
        use_point = hasattr(model, "point_conditioner")
        if use_point and any(
            p.requires_grad for p in model.point_conditioner.encoder.parameters()
        ):
            raise ValueError("utonia_must_remain_frozen")
        group_names = (
            ("lora", "point_feature", "point_geometry", "task")
            if use_point
            else ("lora", "task")
        )
        groups = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and parameter_group(n) == group
                ],
                "lr": c["lora_learning_rate"]
                if group == "lora"
                else c["learning_rate"],
                "name": group,
            }
            for group in group_names
        ]
        if any(not group["params"] for group in groups):
            raise ValueError("missing_trainable_group")
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8
        )
        processor = load_processor(c["model"])
        options = dict(
            conditioning_encoder=model.encode_conditioning,
            use_point=use_point,
            action_history=c.get("action_history", False),
            entity_prefix=c.get("entity_prefix", False),
        )
        train = Actions(
            release, "train", processor, d.device, c["max_action_tokens"], **options
        )
        val = Actions(
            release, "val", processor, d.device, c["max_action_tokens"], **options
        )
        monitor = fixed_validation_actions(
            val.actions, c["seed"], c["validation_sample_actions"]
        )
        d.on_zero(
            lambda: (a.output / "validation-sample.json").write_text(
                json.dumps(
                    {
                        "split": "val",
                        "seed": c["seed"],
                        "actions": [
                            {
                                "record_key": val.rows[ri]["record_key"],
                                "identity": val.rows[ri]["identity"],
                                "action": ai,
                            }
                            for ri, ai in monitor
                        ],
                    },
                    indent=2,
                )
            )
        )
        epoch = cursor = step = seen = skipped = empty_updates = 0
        if saved:
            optimizer.load_state_dict(saved["optimizer"])
            meta = saved["training"]
            epoch, cursor, seen = meta["epoch"], meta["cursor"], meta["seen"]
            step = saved["global_step"]
            skipped = meta.get("skipped", 0)
            empty_updates = meta.get("empty_updates", 0)
            if not 0 <= skipped <= seen or not 0 <= empty_updates <= step:
                raise ValueError("resume_skip_accounting_mismatch")
            if (
                not 0 <= epoch <= 3
                or not 0 <= cursor <= len(train.actions)
                or (epoch == 3 and cursor)
            ):
                raise ValueError("invalid_resume_position")
            if seen != epoch * len(
                train.actions
            ) + cursor or step != epoch * release.updates_per_epoch + math.ceil(
                cursor / 16
            ):
                raise ValueError("resume_exposure_accounting_mismatch")
        if d.rank == 0 and not a.smoke and not a.benchmark_updates:
            dashboard = LiveMonitor(a.output, step if a.resume else None)
        train_module = ActionLossModule(model, collect_metrics=a.smoke)
        wrapped = d.wrap(train_module, unused=True)
        batch_policy = ActionBatchPolicy(
            c["batch_actions"],
            c["batch_max_padded_tokens"],
            c["batch_max_native_entities"],
        )
        if saved:
            local = meta["rank_states"][d.rank]
            restore_rng(local["rng"], d.device)
            for name, buffer in model.named_buffers():
                if name in local["buffers"]:
                    buffer.copy_(local["buffers"][name].to(buffer.device))
        else:
            torch.manual_seed(c["seed"] + d.rank)
            np.random.seed(c["seed"] + d.rank)
            random.seed(c["seed"] + d.rank)
        del saved
        log = d.checked(
            lambda: (a.output / f"metrics-{step:08d}-{time.time_ns()}.jsonl").open("x")
            if d.rank == 0
            else None
        )

        def emit(row):
            def write():
                log.write(json.dumps(row) + "\n")
                log.flush()
                if dashboard is not None:
                    dashboard.emit(row)
                print(json.dumps(row), flush=True)

            d.on_zero(write)

        latest_complete_checkpoint = str(a.resume) if a.resume else None

        def record_skip(corpus, ri, ai, reason, phase):
            event = {
                "kind": "nonfinite_action_skipped",
                "phase": phase,
                "rank": d.rank,
                "step": step + 1 if phase == "train" else step,
                "epoch": epoch,
                "record": corpus.rows[ri]["record_key"],
                "identity": corpus.rows[ri]["identity"],
                "action": ai,
                "reason": reason,
                "checkpoint": latest_complete_checkpoint,
                "code_commit": code_commit,
                "status": "observed; training counts commit only with completed block",
            }
            # Failure-only durable ledger. No file IO is added to healthy actions.
            with (a.output / f"nonfinite-actions-rank-{d.rank}.jsonl").open(
                "a"
            ) as handle:
                handle.write(json.dumps(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            print(json.dumps(event), flush=True)
            return event

        def evaluate(*, full=False):
            receipt = (
                a.output / f"validation-{step:08d}-{'full' if full else 'monitor'}.json"
            )
            if d.checked(receipt.is_file):
                return
            result = {
                **validate(
                    model,
                    val,
                    d,
                    actions=None if full else monitor,
                    on_skip=lambda ri, ai, why: record_skip(val, ri, ai, why, "val"),
                ),
                "step": step,
                "epoch": epoch,
            }
            emit(result)

            def save_result():
                tmp = receipt.with_suffix(".partial")
                tmp.write_text(json.dumps(result, indent=2))
                tmp.replace(receipt)

            d.on_zero(save_result)

        stop_requested = False

        def stop(*_):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        last_checkpoint = None

        def checkpoint():
            nonlocal last_checkpoint, latest_complete_checkpoint
            local = {
                "rng": rng_state(d.device),
                "buffers": {
                    n: b.detach().cpu().clone()
                    for n, b in model.named_buffers()
                    if not n.startswith(("backbone.", "point_conditioner.encoder."))
                },
            }
            states = d.gather(local)

            def write():
                payload = inference_payload(model, c, step)
                payload.update(
                    optimizer=optimizer.state_dict(),
                    scheduler=None,
                    code_commit=code_commit,
                    producer=producer,
                    training={
                        "world": d.world,
                        "data_fingerprint": release.fingerprint,
                        "counts": release.counts,
                        "epoch": epoch,
                        "cursor": cursor,
                        "seen": seen,
                        "skipped": skipped,
                        "effective_actions": seen - skipped,
                        "empty_updates": empty_updates,
                        "optimizer_steps": step - empty_updates,
                        "smoke": a.smoke,
                        "sampler": SAMPLER,
                        "benchmark": bool(a.benchmark_updates),
                        "rank_states": states,
                    },
                )
                dest = a.output / f"step-{step:08d}.pt"
                tmp = dest.with_suffix(".partial")
                torch.save(payload, tmp)
                tmp.replace(dest)
                (a.output / "latest.json").write_text(
                    json.dumps(
                        {
                            "checkpoint": dest.name,
                            "step": step,
                            "epoch": epoch,
                            "cursor": cursor,
                        }
                    )
                )

            d.on_zero(write)
            last_checkpoint = (step, epoch, cursor)
            latest_complete_checkpoint = str(a.output / f"step-{step:08d}.pt")

        gpu = d.gather(
            {
                "name": torch.cuda.get_device_name(d.device),
                "bytes": torch.cuda.get_device_properties(d.device).total_memory,
            }
        )
        launch = {
            "code_commit": code_commit,
            "config": c,
            "counts": release.counts,
            "data_fingerprint": release.fingerprint,
            "gpu_by_rank": gpu,
            "updates_per_epoch": release.updates_per_epoch,
            "expected_updates": 3 * release.updates_per_epoch,
            "nonfinite_policy": "skip_action_keep_slot_and_denominator_v1",
            "resume": str(a.resume) if a.resume else None,
            "smoke": a.smoke,
            "benchmark_updates": a.benchmark_updates,
            "stop_after_update": a.stop_after_update,
            "runtime": runtime,
            "trainable_parameters": {
                g["name"]: sum(p.numel() for p in g["params"]) for g in groups
            },
        }
        d.on_zero(
            lambda: (a.output / f"launch-{time.time_ns()}.json").write_text(
                json.dumps(launch, indent=2)
            )
        )
        if not a.resume:
            d.on_zero(
                lambda: (a.output / "launch.json").write_text(
                    json.dumps(launch, indent=2)
                )
            )
        start = time.monotonic()
        stopped = False
        grad_totals = {g["name"]: 0.0 for g in groups}
        full_interval = c.get("full_validation_every", 0)
        if a.resume and full_interval and step and step % full_interval == 0:
            evaluate()
            evaluate(full=True)
        if a.resume and epoch > 0 and cursor == 0:
            evaluate(
                full=True
            )  # Finish any validation interrupted after an epoch checkpoint.
        while epoch < 3 and not stopped:
            order = record_action_order(train.rows, epoch, c["seed"])
            if a.smoke:
                # Include the longest current representation action in the real DDP startup.
                longest = max(
                    train.actions,
                    key=lambda x: train.rows[x[0]]["action_lengths"][x[1]],
                )
                selected = [longest]
                for pair in smoke_pairs(
                    train.rows, json.loads(Path(c["smoke_selection"]).read_text())
                ):
                    if pair not in selected:
                        selected.append(pair)
                order = selected + [x for x in order if x not in selected]
            for block, per_rank, next_cursor in action_blocks(
                order, 16, d.world, cursor
            ):
                if d.any(
                    stop_requested
                    or (a.smoke and step >= 2)
                    or (a.benchmark_updates and step >= a.benchmark_updates)
                    or (a.stop_after_update and step >= a.stop_after_update)
                ):
                    stopped = True
                    break
                local = per_rank[d.rank]
                began = time.monotonic()
                torch.cuda.reset_peak_memory_stats(d.device)
                train_module.reset()
                prepared_evidence = []
                positions = []
                item_identities = {}
                skip_events = []

                def prepare(pair):
                    nonlocal last_item
                    ri, ai = pair
                    last_item = {
                        "record": train.rows[ri]["record_key"],
                        "action": ai,
                        "step": step + 1,
                    }
                    item, n = train.item(ri, ai)
                    last_item["positions"] = n
                    positions.append(n)
                    item_identities[id(item)] = (ri, ai)
                    if a.smoke:
                        prepared_evidence.append(
                            {
                                **last_item,
                                "rank": d.rank,
                                "point_tokens": item[0]["point_count"],
                                "target_tokens": len(item[1]["value_ids"]),
                                "bank_sizes": {
                                    k: len(v)
                                    for k, v in item[2]["candidate_banks"].items()
                                },
                                "cached_visual": "visual_features" in item[0],
                                "cached_point": "point_regions" in item[0],
                            }
                        )
                    return item

                def on_skip(item, reason):
                    ri, ai = item_identities[id(item)]
                    skip_events.append(record_skip(train, ri, ai, reason, "train"))

                recovery = ActionRecovery(train_module, on_skip)
                # Reuse the proven Batch2 scheduling, no_sync, idle/tail handling,
                # global-block normalization and optimizer path without a new DDP loop.
                update = action_optimizer_update(
                    wrapped,
                    model,
                    optimizer,
                    None,
                    local,
                    prepare=prepare,
                    policy=batch_policy,
                    world_size=d.world,
                    global_action_count=len(block),
                    device=d.device,
                    size_fn=action_size,
                    recovery=recovery,
                )
                audit = audit_gradients(model, d) if a.smoke else None
                norms = gradient_groups(model) if a.smoke else None
                if norms:
                    for name in grad_totals:
                        grad_totals[name] += norms[name]
                if a.smoke:
                    frozen = not use_point or all(
                        not p.requires_grad and p.grad is None
                        for p in model.point_conditioner.encoder.parameters()
                    )
                    if not frozen:
                        raise ValueError("utonia_gradient")
                    with (a.output / f"smoke-actions-rank-{d.rank}.jsonl").open(
                        "a"
                    ) as evidence_log:
                        for evidence in prepared_evidence:
                            evidence_log.write(
                                json.dumps({**evidence, "utonia_frozen": frozen}) + "\n"
                            )
                step += 1
                cursor = next_cursor
                seen += len(block)
                totals = train_module.totals()
                reduced = d.sum(
                    [
                        update["loss_sum"],
                        *totals,
                        sum(positions),
                        update["batched_actions"],
                        update["fallback_actions"],
                        update["nonfinite_skipped"],
                    ]
                )
                skipped_this_update = int(reduced[10])
                skipped += skipped_this_update
                empty_updates += int(not update["optimizer_applied"])
                committed_skip_events = (
                    [e for rows in d.gather(skip_events) for e in rows]
                    if skipped_this_update
                    else []
                )
                times = d.gather(time.monotonic() - began)
                emit(
                    {
                        "kind": "train",
                        "step": step,
                        "epoch": epoch,
                        "cursor": cursor,
                        "seen": seen,
                        "skipped": skipped,
                        "effective_actions": seen - skipped,
                        "empty_updates": empty_updates,
                        "optimizer_steps": step - empty_updates,
                        "loss": reduced[0] / len(block),
                        "value_loss": reduced[1] / len(block),
                        "pointer_loss": reduced[2] / len(block),
                        "token_correct": int(reduced[3]) if a.smoke else None,
                        "token_count": int(reduced[4]),
                        "pointer_correct": int(reduced[5]) if a.smoke else None,
                        "pointer_events": int(reduced[6]),
                        "tokens": int(reduced[7]),
                        "batched_actions": int(reduced[8]),
                        "fallback_actions": int(reduced[9]),
                        "seconds": max(times),
                        "actions_per_second": len(block) / max(times),
                        "nonfinite_skipped_this_update": skipped_this_update,
                        "skipped_action_events": committed_skip_events,
                        "optimizer_applied": update["optimizer_applied"],
                        "gradient_recovery": update.get("gradient_recovery", False),
                        "gradient_norm": update["gradient_norm"],
                        "module_gradients": module_gradients(model)
                        if d.rank == 0 and step % c["validation_every"] == 0
                        else {},
                        "gradient_groups": norms,
                        "gradient_audit": audit,
                        "learning_rates": {
                            g["name"]: g["lr"] for g in optimizer.param_groups
                        },
                        "peak_bytes": d.gather(
                            torch.cuda.max_memory_allocated(d.device)
                        ),
                    }
                )
                if step % c["save_every"] == 0:
                    checkpoint()
                if (
                    not a.smoke
                    and not a.benchmark_updates
                    and step % c["validation_every"] == 0
                ):
                    evaluate()
                    if full_interval and step % full_interval == 0:
                        evaluate(full=True)
            if not stopped:
                epoch += 1
                cursor = 0
                emit(
                    {
                        "kind": "epoch_complete",
                        "epoch": epoch,
                        "step": step,
                        "seen": seen,
                    }
                )
                checkpoint()
                if not a.smoke and not a.benchmark_updates:
                    evaluate(full=True)
        if last_checkpoint != (step, epoch, cursor):
            checkpoint()
        if (
            a.smoke
            and c.get("entity_prefix")
            and (skipped or empty_updates or seen != 32)
        ):
            raise ValueError(
                f"incomplete_round4_smoke:{seen=}:{skipped=}:{empty_updates=}"
            )
        if a.smoke and (
            step != 2
            or any(not math.isfinite(v) or v <= 0 for v in grad_totals.values())
        ):
            raise ValueError(
                "smoke_incomplete_or_missing_gradient_groups:" + str(grad_totals)
            )
        if epoch == 3 and not a.smoke:
            if step != 3 * release.updates_per_epoch or seen != 3 * len(train.actions):
                raise ValueError("three_epoch_accounting_mismatch")
            evaluate(full=True)
        summary = {
            "step": step,
            "epoch": epoch,
            "cursor": cursor,
            "seen": seen,
            "skipped": skipped,
            "effective_actions": seen - skipped,
            "empty_updates": empty_updates,
            "optimizer_steps": step - empty_updates,
            "complete": epoch == 3 and not a.smoke,
            "smoke": a.smoke,
            "benchmark": bool(a.benchmark_updates),
            "invocation_seconds": time.monotonic() - start,
            "checkpoint": f"step-{step:08d}.pt",
            "gradient_totals": grad_totals,
        }
        d.on_zero(
            lambda: (a.output / "summary.json").write_text(
                json.dumps(summary, indent=2)
            )
        )
        d.on_zero(
            lambda: (a.output / "inference.json").write_text(
                json.dumps(
                    {
                        "checkpoint": summary["checkpoint"],
                        "model": c["model"],
                        "point_weights": c["point_weights"],
                        "training_indexes": c["training_indexes"],
                        "contract": CONTRACT,
                    },
                    indent=2,
                )
            )
        )
    except BaseException as exc:
        # Fatal OOM/asset failures retain the last complete checkpoint; never skip.
        a.output.mkdir(parents=True, exist_ok=True)
        failure = {
            "error": repr(exc),
            "action": last_item,
            "action_note": "last prepared item; failing forward group is in error",
            "code_commit": locals().get("code_commit"),
            "last_completed_step": locals().get("step"),
            "resume": str(a.resume) if a.resume else None,
            "checkpoint": locals().get("latest_complete_checkpoint"),
        }
        (a.output / f"failure-rank-{d.rank}-{time.time_ns()}.json").write_text(
            json.dumps(failure)
        )
        raise
    finally:
        if dashboard is not None:
            dashboard.close()
        if log:
            log.close()
        d.close()


if __name__ == "__main__":
    main()
