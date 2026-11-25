"""Complete-program SFT: per-record token CE, torchrun/NCCL DDP, global batch contract."""

import argparse
from collections import Counter
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from cadquery_baseline.data.programs import (
    backbone,
    encode,
    key,
    write_json,
    write_jsonl,
    digest,
)
from cadquery_baseline.data.record_reader import iter_records
from cadquery_baseline.conditioning import image_point
from cadquery_baseline.training.distributed import (
    Distributed,
    balanced_block,
    rng_state,
    restore_rng,
    audit_gradients,
)
from cadquery_baseline.training.validation import (
    evaluate_loss as distributed_evaluate_loss,
)

FORMAT = "exp3-oneshot-ddp-v2"


def phase(name):
    import resource

    print(
        json.dumps(
            {
                "phase": name,
                "rank": int(os.environ.get("RANK", 0)),
                "unix_time": time.time(),
                "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        ),
        flush=True,
    )


def build(config, device):
    phase("qwen_load_start")
    api = backbone
    model = api.load_qwen35(
        config["model"], dtype=torch.bfloat16, attention_implementation="sdpa"
    )
    phase("qwen_load_done")
    api.inject_lora(
        model,
        rank=config["lora_rank"],
        alpha=config["lora_alpha"],
        dropout=0.0,
        language=True,
        vision=False,
    )
    model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False
    phase("qwen_to_device_start")
    model = model.to(device)
    phase("qwen_to_device_done")
    phase("point_model_init_start")
    model = (
        image_point.ImagePointModel(model, config)
        if image_point.enabled(config)
        else model
    )
    phase("point_model_init_done")
    return model


def load_adapter(model, saved):
    if saved["format"] not in ("exp3-oneshot-lora-v1", FORMAT, image_point.FORMAT):
        raise ValueError("unknown checkpoint format")
    expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(expected) != set(saved["model"]) or any(
        expected[n].shape != v.shape for n, v in saved["model"].items()
    ):
        raise ValueError("adapter configuration mismatch")
    model.load_state_dict(saved["model"], strict=False)


def train(args, config, d):
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_format = image_point.FORMAT if image_point.enabled(config) else FORMAT

    def encode_record(processor, row):
        return (
            image_point.encode(processor, row, config)
            if image_point.enabled(config)
            else encode(processor, row, config["max_length"])
        )

    accumulation = config["grad_accumulation"]
    global_batch = d.world * accumulation
    if config.get("per_gpu_batch", 1) != 1:
        raise ValueError("per_gpu_batch must be 1 for per-record CE")
    if (
        config.get("world_size", d.world) != d.world
        or config.get("global_batch", global_batch) != global_batch
    ):
        raise ValueError(
            "world_size/accumulation/global_batch mismatch; exposures must not change"
        )
    if (
        config.get("requires_published_release")
        and not (Path(config["release"]) / "complete.json").is_file()
    ):
        raise ValueError("Full training requires final published v3 complete.json")

    def read_indexes():
        train = list(iter_records(config["train_index"]))
        val = list(iter_records(config["val_index"]))
        if len(train) != config["expected_train_records"]:
            raise ValueError("Train count mismatch")
        if len(set(map(key, train))) != len(train) or set(map(key, train)) & set(
            map(key, val)
        ):
            raise ValueError("record overlap/duplicates")
        for field in ["group_key", "lineage_key"]:
            if {(r["source"], r[field]) for r in train} & {
                (r["source"], r[field]) for r in val
            }:
                raise ValueError(f"{field} leakage")
        if config.get("requires_published_release") and any(
            r.get("publication_status") == "v3_staged_not_published" for r in train
        ):
            raise ValueError(
                "Unpublished staging locators cannot be used for full training"
            )
        return train, val

    train_rows, val = d.checked(read_indexes)
    # Optional exact exposure budget; legacy configs retain their original loop.
    epochs = config.get("epochs")
    if epochs is not None and (type(epochs) is not int or epochs <= 0):
        raise ValueError(
            "epochs must be a positive integer of source-balanced exposure equivalents"
        )
    planned_draws = (
        len(train_rows) * epochs
        if epochs is not None
        else config["updates"] * global_batch
    )
    if (planned_draws + global_batch - 1) // global_batch != config["updates"]:
        raise ValueError(
            "updates must equal ceil(exact exposure budget / global_batch)"
        )
    hashes = {
        s: digest(Path(config[s + "_index"]).read_bytes()) for s in ["train", "val"]
    }
    if any(h != hashes for h in d.gather(hashes)):
        raise ValueError("ranks see different indexes")
    if image_point.enabled(config) and any(
        hashes[s] != config["release_receipt"][s]["sha256"] for s in hashes
    ):
        raise ValueError("Image+PC must use the completed baseline index bytes")
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    processor = backbone.load_processor(config["model"])
    counts = Counter(r["source"] for r in train_rows)
    groups = {
        s: [i for i, r in enumerate(train_rows) if r["source"] == s]
        for s in sorted(counts)
    }
    cached = {}
    lengths = []
    failures = []
    if config.get("preflight_all"):
        for r in (train_rows + val)[d.rank :: d.world]:
            try:
                batch, stats = encode_record(processor, r)
                cached[key(r)] = batch
                lengths.append(
                    {"key": key(r), "source": r["source"], "split": r["split"], **stats}
                )
            except Exception as exc:
                failures.append({"key": key(r), "rank": d.rank, "error": repr(exc)})
        lengths = [x for part in d.gather(lengths) for x in part]
        failures = [x for part in d.gather(failures) for x in part]
        d.on_zero(
            lambda: (
                write_jsonl(args.output / "token_lengths.jsonl", lengths),
                write_jsonl(args.output / "input_errors.jsonl", failures),
            )
        )
        if failures:
            raise ValueError("preflight failed; no samples discarded")
    d.on_zero(
        lambda: write_json(
            args.output / "sampling.json",
            {
                "source_counts": counts,
                "source_probability": {s: 1 / len(counts) for s in counts},
                "record_probability": {
                    s: 1 / (len(counts) * n) for s, n in counts.items()
                },
                "global_batch": global_batch,
                "records_per_rank": accumulation,
                "world_size": d.world,
                "loss": "mean of per-record program-token CE over global batch",
                "draws": "uniform source; uniform records without replacement within source/global block; replacement across updates",
                "planned_updates": config["updates"],
                "planned_global_record_draws": planned_draws,
                "epochs": epochs,
                "epoch_definition": "source-balanced record-count exposure equivalents; not exhaustive passes",
                "index_sha256": hashes,
            },
        )
    )
    d.on_zero(lambda: write_json(args.output / "config.json", config))
    started = time.monotonic()
    model = d.checked(lambda: build(config, d.device))
    model.train()
    model.model.visual.eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"]
    )
    step = 0
    tokens = 0
    draw_counts = Counter()
    resume_rng = None
    if args.resume:
        saved = d.checked(
            lambda: torch.load(args.resume, map_location="cpu", weights_only=False)
        )
        if saved["format"] != checkpoint_format:
            raise ValueError(
                "DDP resume requires v2 rank/RNG checkpoint; v1 is inference-only"
            )
        for field in [
            "model",
            "max_length",
            "lora_rank",
            "lora_alpha",
            "seed",
            "learning_rate",
        ]:
            if saved["config"][field] != config[field]:
                raise ValueError(f"resume configuration differs: {field}")
        if (
            saved["world_size"] != d.world
            or saved["global_batch"] != global_batch
            or saved["index_sha256"] != hashes
        ):
            raise ValueError("resume world/batch/index differs")
        if (
            image_point.enabled(config) or image_point.enabled(saved["config"])
        ) and saved["config"].get("pointcloud") != config.get("pointcloud"):
            raise ValueError("resume pointcloud configuration differs")
        if saved["config"].get("epochs") != epochs:
            raise ValueError("resume exact exposure budget differs")
        d.checked(lambda: load_adapter(model, saved))
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        tokens = saved["program_tokens"]
        draw_counts.update(saved["draw_counts"])
        if epochs is not None and sum(draw_counts.values()) != min(
            step * global_batch, planned_draws
        ):
            raise ValueError("resume exposure count differs from sampler cursor")
        resume_rng = saved["rng_by_rank"][d.rank]
        del saved
    phase("ddp_wrap_start")
    wrapped = d.wrap(model)
    phase("ddp_wrap_done")
    # DDP construction broadcasts parameters; restore local RNG only afterwards.
    if resume_rng:
        restore_rng(resume_rng, d.device)
    else:
        torch.manual_seed(config["seed"] + d.rank)
        random.seed(config["seed"] + d.rank)
        np.random.seed(config["seed"] + d.rank)

    def batch_for(row):
        value = cached.get(key(row))
        if value is None:
            value = encode_record(processor, row)[0]
        return {k: v.to(d.device) for k, v in value.items()}

    def evaluate_loss(tag):
        return distributed_evaluate_loss(model, val, batch_for, d, args.output, tag)

    def checkpoint():
        states = d.gather(rng_state(d.device))

        def publish():
            names = {n for n, p in model.named_parameters() if p.requires_grad}
            state = {
                n: t.detach().cpu() for n, t in model.state_dict().items() if n in names
            }
            path = args.output / f"step-{step:06d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "format": checkpoint_format,
                    "model": state,
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "config": config,
                    "world_size": d.world,
                    "global_batch": global_batch,
                    "index_sha256": hashes,
                    "rng_by_rank": states,
                    "program_tokens": tokens,
                    "draw_counts": dict(draw_counts),
                    "sampler": {"seed": config["seed"], "next_global_step": step},
                },
                tmp,
            )
            tmp.replace(path)

        d.on_zero(publish)

    import platform, transformers, peft

    environment = {
        "rank": d.rank,
        "device": str(d.device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(d.device)
        if d.device.type == "cuda"
        else None,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    }
    environments = d.gather(environment)
    d.on_zero(lambda: write_json(args.output / "environment.json", environments))
    phase("initial_validation_start")
    before = evaluate_loss(f"step-{step:06d}") if config.get("evaluate", True) else None
    phase("initial_validation_done")
    if d.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(d.device)
    train_start = time.monotonic()
    start_step = step
    log = d.checked(
        lambda: (args.output / f"metrics-from-{step:06d}-{time.time_ns()}.jsonl").open(
            "x"
        )
        if d.rank == 0
        else None
    )
    try:
        while step < config["updates"]:
            if d.any(time.monotonic() - train_start > config["budget_seconds"]):
                break
            actual_batch = min(global_batch, planned_draws - step * global_batch)
            # Preserve the old full-block draw stream, including its final prefix.
            block = balanced_block(groups, config["seed"], step, global_batch)[
                :actual_batch
            ]
            microsteps = (actual_batch + d.world - 1) // d.world
            indices = [
                block[i] if i < actual_batch else None
                for i in range(d.rank, microsteps * d.world, d.world)
            ]
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            local_tokens = 0
            local_rows = []
            update_start = time.monotonic()
            for micro, index in enumerate(indices):
                # A zero-weight forward keeps DDP/check collectives aligned on the
                # uneven tail. It is never counted as a sample or supervised token.
                active = index is not None
                row = train_rows[index if active else block[0]]
                try:
                    b = d.checked(lambda: batch_for(row))
                except Exception as exc:
                    error = str(exc)
                    d.on_zero(
                        lambda: write_json(
                            args.output / f"input-error-step-{step}.json",
                            {"global_indices": block, "error": error},
                        )
                    )
                    raise
                with d.no_sync(wrapped, micro == microsteps - 1):
                    loss = wrapped(**b, use_cache=False).loss
                    if d.any(not bool(torch.isfinite(loss))):
                        raise FloatingPointError("nonfinite loss")
                    # Keep full batches bit-for-bit on the original loss path.
                    scaled = (
                        loss / accumulation
                        if actual_batch == global_batch
                        else loss * (d.world / actual_batch if active else 0.0)
                    )
                    scaled.backward()
                if active:
                    loss_sum += float(loss.detach())
                    n = int((b["labels"] != -100).sum())
                    local_tokens += n
                    local_rows.append(
                        {
                            "key": key(row),
                            "source": row["source"],
                            "rank": d.rank,
                            "program_tokens": n,
                            "sequence_tokens": b["input_ids"].shape[1],
                            **(
                                {"point_tokens": int(b["point_count"])}
                                if "point_count" in b
                                else {}
                            ),
                        }
                    )
            audit = audit_gradients(model, d) if config.get("audit_gradients") else None
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
            )
            if d.any(not np.isfinite(grad)):
                raise FloatingPointError("nonfinite gradient")
            optimizer.step()
            step += 1
            if d.device.type == "cuda":
                torch.cuda.synchronize(d.device)
            loss_total, new_tokens = d.sum([loss_sum, local_tokens])
            tokens += int(new_tokens)
            rows = [r for part in d.gather(local_rows) for r in part]
            draw_counts.update(r["source"] for r in rows)
            seconds = max(d.gather(time.monotonic() - update_start))
            peak = max(
                d.gather(
                    torch.cuda.max_memory_allocated(d.device)
                    if d.device.type == "cuda"
                    else 0
                )
            )
            metric = {
                "step": step,
                "loss": loss_total / actual_batch,
                "grad_norm": grad,
                "program_tokens_cumulative": tokens,
                "seconds": seconds,
                "peak_memory_bytes": peak,
                "global_batch": actual_batch,
                "records": rows,
                "gradient_audit": audit,
            }

            def emit():
                log.write(json.dumps(metric) + "\n")
                log.flush()
                print(json.dumps(metric), flush=True)

            d.on_zero(emit)
            if step % config["save_every"] == 0:
                checkpoint()
        checkpoint()
        training_seconds = time.monotonic() - train_start
        after = (
            evaluate_loss(f"final-{step:06d}") if config.get("evaluate", True) else None
        )
        d.on_zero(
            lambda: write_json(
                args.output / "summary.json",
                {
                    "completed_updates": step,
                    "new_updates": step - start_step,
                    "requested_updates": config["updates"],
                    "global_batch": global_batch,
                    "global_record_draws": sum(draw_counts.values()),
                    "program_tokens": tokens,
                    "actual_draw_counts": draw_counts,
                    "planned_global_record_draws": planned_draws,
                    "exposure_epochs_completed": sum(draw_counts.values())
                    / len(train_rows),
                    "training_complete": step == config["updates"]
                    and sum(draw_counts.values()) == planned_draws,
                    "heldout_loss_before": before,
                    "heldout_loss_after": after,
                    "training_seconds": training_seconds,
                    "wall_seconds": time.monotonic() - started,
                    "checkpoint": str(args.output / f"step-{step:06d}.pt"),
                },
            )
        )
    finally:
        if log:
            log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    print(
        json.dumps(
            {
                "phase": "trainer_entered",
                "rank": int(os.environ.get("RANK", 0)),
                "output": str(args.output),
                "resume": str(args.resume) if args.resume else None,
            }
        ),
        flush=True,
    )
    d = Distributed(config.get("device", "cuda"))
    try:
        print(
            json.dumps(
                {
                    "phase": "training_process_group_ready",
                    "rank": d.rank,
                    "world_size": d.world,
                }
            ),
            flush=True,
        )
        train(args, config, d)
    finally:
        d.close()


if __name__ == "__main__":
    main()
