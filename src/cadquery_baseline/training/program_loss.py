"""Bound the vocabulary-projection workspace for long image-to-CQ programs."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def chunked_program_loss(head, hidden, labels, chunk_size=1024):
    # Causal shift: the last prompt state predicts the first program token.
    targets = labels[:, 1:]
    active = targets != -100
    states = hidden[:, :-1][active]
    targets = targets[active]

    def token_sum(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="sum")

    # Recompute only the head/CE during backward, not the multimodal backbone.
    # A mean of block means would overweight the last, shorter block.
    losses = [
        checkpoint(token_sum, x, y, use_reentrant=False, preserve_rng_state=False)
        for x, y in zip(
            states.split(chunk_size), targets.split(chunk_size), strict=True
        )
    ]
    return torch.stack(losses).sum() / targets.numel()


class ProgramLoss(nn.Module):
    """DDP forward only. Keep the underlying model's checkpoint keys unchanged."""

    def __init__(self, model, *, image_only):
        super().__init__()
        self.model = model
        self.image_only = image_only

    def forward(self, labels, **inputs):
        if not self.image_only or labels.size(1) <= 4096:
            return self.model(**inputs, labels=labels, use_cache=False).loss
        hidden = self.model.model(**inputs, use_cache=False)[0]
        return chunked_program_loss(self.model.lm_head, hidden, labels)
