"""Deterministic action order and optimizer-boundary resume cursor."""

from __future__ import annotations

import hashlib
import random


def action_order(entries, epoch: int, seed: int):
    """Shuffle records, then keep each record's actions contiguous for pack reuse."""
    records = sorted(entries, key=lambda item: tuple(item["identity"]))
    random.Random(seed + epoch).shuffle(records)
    return [
        (tuple(row["identity"]), step["action_index"])
        for row in records
        for step in row["steps"]
    ]


def rank_order(order, rank: int, world_size: int):
    if not 0 <= rank < world_size:
        raise ValueError("invalid distributed rank")
    return order[rank::world_size]


def order_digest(order):
    h = hashlib.sha256()
    for identity, action in order:
        h.update("\0".join((*identity, str(action))).encode())
        h.update(b"\n")
    return h.hexdigest()


def logical_batches(order, accumulation: int, start: int = 0):
    """Yield complete optimizer steps; cursor excludes prefetched examples."""
    if (
        accumulation < 1
        or start < 0
        or start > len(order)
        or (start != len(order) and start % accumulation)
    ):
        raise ValueError("resume cursor must be a completed optimizer-step boundary")
    for offset in range(start, len(order), accumulation):
        yield (
            order[offset : offset + accumulation],
            offset + len(order[offset : offset + accumulation]),
        )


def optimizer_blocks(order, accumulation: int, world_size: int, start: int = 0):
    """Global optimizer blocks; uneven terminal block covers every real action once.

    Cursor is global consumed samples. Each rank takes block[rank::world_size],
    at most accumulation serial microbatches, each containing one real action.
    Empty ranks join gradient collectives without creating fake supervised IDs.
    """
    if world_size < 1:
        raise ValueError("invalid world size")
    yield from logical_batches(order, accumulation * world_size, start)


def identity_collate(batch):
    """Top-level pickleable collator for spawn workers."""
    return batch
