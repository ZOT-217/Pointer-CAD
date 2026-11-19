from models.crs_pointercad.action_order import (
    action_order,
    logical_batches,
    optimizer_blocks,
    order_digest,
    rank_order,
    identity_collate,
)
from torch.utils.data import DataLoader


def test_optimizer_cursor_skips_no_prefetched_samples():
    entries = [
        {
            "identity": ["d", "b", "0", "v0"],
            "steps": [{"action_index": i} for i in range(3)],
        },
        {
            "identity": ["d", "a", "0", "v0"],
            "steps": [{"action_index": i} for i in range(4)],
        },
    ]
    order = action_order(entries, 0, 19)
    batches = list(logical_batches(order, 2))
    assert batches[-1][1] == len(order)
    assert list(logical_batches(order, 2, batches[0][1]))[0][0] == batches[1][0]
    assert order_digest(order) == order_digest(order)


def test_rank_order_is_disjoint_and_deterministic():
    order = [(("d", str(i), "0", "v0"), 0) for i in range(9)]
    assert set(rank_order(order, 0, 2)).isdisjoint(rank_order(order, 1, 2))
    assert sorted(rank_order(order, 0, 2) + rank_order(order, 1, 2)) == sorted(order)
    assert rank_order(order, 1, 2) == rank_order(order, 1, 2)


def test_prefetch_does_not_advance_logical_resume_cursor():
    order = [(("d", str(i), "0", "v0"), 0) for i in range(12)]
    loader = DataLoader(
        order,
        batch_size=3,
        num_workers=2,
        prefetch_factor=2,
        collate_fn=lambda batch: batch,
    )
    first = next(iter(loader))
    cursor = len(first)  # One completed optimizer step; prefetched IDs are ignored.
    resumed = [
        item
        for batch in DataLoader(
            order[cursor:],
            batch_size=3,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=lambda batch: batch,
        )
        for item in batch
    ]
    assert first + resumed == order


def test_global_cursor_with_accumulation_uneven_tail_and_worker_prefetch():
    order = [(("d", str(i), "0", "v0"), i % 3) for i in range(23)]
    blocks = list(optimizer_blocks(order, accumulation=3, world_size=2))
    assert [end for _, end in blocks] == [6, 12, 18, 23]
    loader = DataLoader(
        blocks,
        batch_size=None,
        num_workers=2,
        prefetch_factor=2,
        collate_fn=identity_collate,
    )
    iterator = iter(loader)
    first, cursor = next(iterator)
    del iterator, loader
    remaining = list(optimizer_blocks(order, 3, 2, cursor))
    resumed = list(
        DataLoader(
            remaining,
            batch_size=None,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=identity_collate,
        )
    )
    consumed = first + [sample for block, _ in resumed for sample in block]
    assert consumed == order
    assert all(len(block[rank::2]) <= 3 for block, _ in blocks for rank in (0, 1))
    assert len(blocks[-1][0][1::2]) == 2
    assert list(optimizer_blocks(order, 3, 2, len(order))) == []
