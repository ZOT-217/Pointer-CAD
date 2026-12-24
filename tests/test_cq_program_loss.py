"""Compare the CQ long-program path to unchunked causal LM loss and gradients."""

import torch
from torch import nn
from torch.nn import functional as F

from cadquery_baseline.training.program_loss import chunked_program_loss


def test_chunked_causal_loss_matches_full_with_mask_and_short_tail():
    torch.manual_seed(12)
    head = nn.Linear(13, 37, bias=False)
    hidden = torch.randn(1, 29, 13, requires_grad=True)
    labels = torch.randint(0, 37, (1, 29))
    labels[:, :6] = -100
    expected = F.cross_entropy(
        head(hidden)[:, :-1].flatten(0, 1), labels[:, 1:].flatten()
    )
    actual = chunked_program_loss(head, hidden, labels, chunk_size=7)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (hidden, head.weight)),
        torch.autograd.grad(expected, (hidden, head.weight)),
    )
