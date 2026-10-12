"""Deterministic action order and optimizer-boundary resume cursor."""
from __future__ import annotations

import hashlib
import random


def action_order(entries, epoch: int, seed: int):
    """Shuffle records, then keep each record's actions contiguous for pack reuse."""
    records = sorted(entries, key=lambda item: tuple(item["identity"]))
    random.Random(seed + epoch).shuffle(records)
    return [(tuple(row["identity"]), step["action_index"])
            for row in records for step in row["steps"]]


def rank_order(order, rank: int, world_size: int):
    if not 0 <= rank < world_size:
        raise ValueError("invalid distributed rank")
    # Drop the tail so every rank has the same number of distinct actions.
    return order[:len(order) // world_size * world_size][rank::world_size]


def order_digest(order):
    h = hashlib.sha256()
    for identity, action in order:
        h.update("\0".join((*identity, str(action))).encode())
        h.update(b"\n")
    return h.hexdigest()


def logical_batches(order, accumulation: int, start: int = 0):
    """Yield complete optimizer steps; cursor excludes prefetched examples."""
    if accumulation < 1 or start < 0 or start > len(order) or start % accumulation:
        raise ValueError("resume cursor must be a completed optimizer-step boundary")
    for offset in range(start, len(order), accumulation):
        yield order[offset:offset + accumulation], offset + len(order[offset:offset + accumulation])
