"""Complete held-out loss, sharded across ranks with bounded collective waits."""

import json
import math
import time

import torch

from cadquery_baseline.data.programs import key, write_json
from cadquery_baseline.training.distributed import rng_state, restore_rng


def evaluate_loss(model, rows, batch_for, distributed, output, tag):
    d = distributed
    state = rng_state(d.device)
    was_training = model.training
    visual_training = model.model.visual.training
    started = time.monotonic()
    examples = []
    model.eval()
    try:
        d.on_zero(
            lambda: print(
                json.dumps(
                    {
                        "event": "validation_start",
                        "tag": tag,
                        "records": len(rows),
                        "world_size": d.world,
                    }
                ),
                flush=True,
            )
        )
        with torch.no_grad():
            # Every rank executes the same number of rounds, including the tail.
            # Each collective waits for at most one record per rank, not a whole
            # rank-zero validation pass. Use the unwrapped model: no DDP forward.
            for start in range(0, len(rows), d.world):
                index = start + d.rank

                def evaluate_one():
                    if index >= len(rows):
                        return None
                    row = rows[index]
                    try:
                        batch = batch_for(row)
                        tokens = int((batch["labels"] != -100).sum())
                        loss = float(model(**batch, use_cache=False).loss)
                        if tokens <= 0 or not math.isfinite(loss):
                            raise ValueError(
                                f"invalid validation loss/tokens: {loss}/{tokens}"
                            )
                        return {
                            "index": index,
                            "key": key(row),
                            "source": row["source"],
                            "rank": d.rank,
                            "loss": loss,
                            "program_tokens": tokens,
                        }
                    except Exception as exc:
                        raise RuntimeError(
                            f"validation record {key(row)}: {exc}"
                        ) from exc

                try:
                    example = d.checked(evaluate_one)
                except Exception as exc:
                    error = str(exc)
                    d.on_zero(
                        lambda: write_json(
                            output / f"heldout-{tag}-error.json",
                            {
                                "tag": tag,
                                "round_start": start,
                                "completed_records": len(examples),
                                "error": error,
                                "samples_discarded": False,
                            },
                        )
                    )
                    raise
                examples.extend(item for item in d.gather(example) if item is not None)
                # First round and every 16 rounds expose real progress in ACP logs.
                if (
                    start == 0
                    or (start // d.world + 1) % 16 == 0
                    or len(examples) == len(rows)
                ):
                    d.on_zero(
                        lambda: print(
                            json.dumps(
                                {
                                    "event": "validation_progress",
                                    "tag": tag,
                                    "completed_records": len(examples),
                                    "total_records": len(rows),
                                    "seconds": time.monotonic() - started,
                                }
                            ),
                            flush=True,
                        )
                    )
        if [r["index"] for r in examples] != list(range(len(rows))):
            raise AssertionError("validation coverage/order mismatch")
        ntokens = sum(r["program_tokens"] for r in examples)
        value = (
            sum(r["loss"] * r["program_tokens"] for r in examples) / ntokens
            if ntokens
            else None
        )
        record_mean = (
            sum(r["loss"] for r in examples) / len(examples) if examples else None
        )
        d.on_zero(
            lambda: write_json(
                output / f"heldout-{tag}.json",
                {
                    "examples": examples,
                    "token_weighted_loss": value,
                    "record_mean_loss": record_mean,
                    "program_tokens": ntokens,
                    "records": len(examples),
                    "world_size": d.world,
                    "seconds": time.monotonic() - started,
                },
            )
        )
        return value
    finally:
        model.train(was_training)
        model.model.visual.train(visual_training)
        restore_rng(state, d.device)
