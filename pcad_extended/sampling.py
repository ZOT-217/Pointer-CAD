"""Exact existing action-block sampler from scripts/pointer_v05_ddp.py."""
def action_blocks(order, global_actions, world_size, start_cursor=0):
    """Yield full or final partial global blocks without duplicating actions."""
    if global_actions < world_size or global_actions % world_size or start_cursor < 0 or start_cursor > len(order):
        raise ValueError("global actions must be a multiple of world size; cursor must be in the epoch")
    if start_cursor != len(order) and start_cursor % global_actions:
        raise ValueError("resume cursor is not at a global optimizer boundary")
    for cursor in range(start_cursor, len(order), global_actions):
        block = order[cursor:cursor + global_actions]
        per_rank = [[] for _ in range(world_size)]
        offset = (cursor // global_actions) % world_size
        for index, action in enumerate(block):
            per_rank[(offset + index) % world_size].append(action)
        yield block, per_rank, cursor + len(block)

