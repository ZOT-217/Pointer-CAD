"""Exact existing action-block sampler from scripts/pointer_v05_ddp.py."""

import random

SAMPLER = "record_shuffle_contiguous_actions_v1"


def record_action_order(rows, epoch, seed):
    """Old action_order.py policy: shuffle records, preserve their action order."""
    records = sorted(range(len(rows)), key=lambda i: tuple(rows[i]["identity"]))
    random.Random(seed + epoch).shuffle(records)
    return [(ri, ai) for ri in records for ai in range(rows[ri]["actions"] + 1)]


def fixed_validation_actions(actions, seed, count=256):
    # Sample actions once; sort only for cache locality. Identical in both modalities.
    return sorted(random.Random(seed).sample(actions, min(count, len(actions))))


def action_blocks(order, global_actions, world_size, start_cursor=0):
    """Yield full or final partial global blocks without duplicating actions."""
    if (
        global_actions < world_size
        or global_actions % world_size
        or start_cursor < 0
        or start_cursor > len(order)
    ):
        raise ValueError(
            "global actions must be a multiple of world size; cursor must be in the epoch"
        )
    if start_cursor != len(order) and start_cursor % global_actions:
        raise ValueError("resume cursor is not at a global optimizer boundary")
    for cursor in range(start_cursor, len(order), global_actions):
        block = order[cursor : cursor + global_actions]
        per_rank = [[] for _ in range(world_size)]
        offset = (cursor // global_actions) % world_size
        for index, action in enumerate(block):
            per_rank[(offset + index) % world_size].append(action)
        yield block, per_rank, cursor + len(block)


def smoke_pairs(rows, examples):
    pairs = []
    for example in examples:
        matches = [
            i
            for i, row in enumerate(rows)
            if row["record_key"] == example["record_key"]
            and ("source" not in example or row["source"] == example["source"])
        ]
        if len(matches) != 1:
            raise ValueError(f"missing_or_ambiguous_smoke_record:{example}")
        i = matches[0]
        action = example["action"]
        if type(action) is not int or not 0 <= action <= rows[i]["actions"]:
            raise ValueError(f"invalid_smoke_action:{example}")
        pairs.append((i, action))
    return pairs
