"""Tie-invariant fixed-evaluation ranking for single-positive Pointer slots."""

from __future__ import annotations

import torch


def fixed_slot_ranking(logits: torch.Tensor, target: int) -> dict:
    scores = logits.detach().float().flatten()
    if (
        logits.ndim != 1
        or not 0 <= target < len(scores)
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("fixed evaluation requires a finite 1-D bank and valid target")
    positive = scores[target]
    higher = int((scores > positive).sum())
    equal = int((scores == positive).sum())
    first, last = higher + 1, higher + equal
    negative = scores.clone()
    negative[target] = -torch.inf
    margin = float(positive - negative.max()) if len(scores) > 1 else None
    return {
        "strict_top1": int(last == 1),
        "inclusive_top1": int(first == 1),
        "tie_aware_mrr": sum(1.0 / rank for rank in range(first, last + 1)) / equal,
        "rank_min": first,
        "rank_max": last,
        "equal_score_candidates": equal,
        "margin": margin,
        "predicted_index": int(scores.argmax()),
    }
