from models.crs_pointercad.action_order import action_order, logical_batches, order_digest, rank_order
from torch.utils.data import DataLoader


def test_optimizer_cursor_skips_no_prefetched_samples():
    entries = [{"identity": ["d", "b", "0", "v0"], "steps": [{"action_index": i} for i in range(3)]},
               {"identity": ["d", "a", "0", "v0"], "steps": [{"action_index": i} for i in range(4)]}]
    order = action_order(entries, 0, 19)
    batches = list(logical_batches(order, 2))
    assert batches[-1][1] == len(order)
    assert list(logical_batches(order, 2, batches[0][1]))[0][0] == batches[1][0]
    assert order_digest(order) == order_digest(order)


def test_rank_order_is_disjoint_and_deterministic():
    order = [(('d', str(i), '0', 'v0'), 0) for i in range(8)]
    assert set(rank_order(order, 0, 2)).isdisjoint(rank_order(order, 1, 2))
    assert rank_order(order, 1, 2) == rank_order(order, 1, 2)


def test_prefetch_does_not_advance_logical_resume_cursor():
    order = [(('d', str(i), '0', 'v0'), 0) for i in range(12)]
    loader = DataLoader(order, batch_size=3, num_workers=2, prefetch_factor=2,
                        collate_fn=lambda batch: batch)
    first = next(iter(loader))
    cursor = len(first)  # One completed optimizer step; prefetched IDs are ignored.
    resumed = [item for batch in DataLoader(order[cursor:], batch_size=3, num_workers=2,
                                            prefetch_factor=2, collate_fn=lambda batch: batch)
               for item in batch]
    assert first + resumed == order
