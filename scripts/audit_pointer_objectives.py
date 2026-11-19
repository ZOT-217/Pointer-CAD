#!/usr/bin/env python3
"""CPU numerical study, not an accuracy experiment or Qwen training update."""

import argparse, json
from pathlib import Path
import torch
from models.crs_pointercad.selection import remaining_set_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for n, k in [
        (96, 12),
        (428, 16),
        (10476, 483),
        (20445, 280),
        (840, 280),
        (483, 483),
    ]:
        pos = torch.arange(n) < k
        valid = torch.ones(n, dtype=torch.bool)
        for pattern in ["zero", "easy_positive", "hard_negative", "positive_saturated"]:
            x = torch.zeros(n)
            if pattern == "easy_positive":
                x[0] = 10
            if pattern == "hard_negative" and k < n:
                x[k] = 10
            if pattern == "positive_saturated":
                x[pos] = 8
                x[~pos] = 0
            for objective in ["bce", "softmax"]:
                z = x.clone().requires_grad_()
                loss, _ = remaining_set_loss(
                    [z], [pos], [valid], [True], objective=objective
                )
                loss.backward()
                g = z.grad
                neg = g[~pos]
                pg = g[pos]
                rows.append(
                    dict(
                        bank=n,
                        positive=k,
                        pattern=pattern,
                        objective=objective,
                        loss=float(loss),
                        positive_gradient_l1=float(pg.abs().sum()),
                        negative_gradient_l1=float(neg.abs().sum()),
                        largest_positive_share=float(pg.abs().max() / pg.abs().sum())
                        if pg.abs().sum()
                        else 0,
                        largest_negative_share=float(neg.abs().max() / neg.abs().sum())
                        if neg.numel() and neg.abs().sum()
                        else 0,
                        first_positive_gradient=float(pg[0]),
                        last_positive_gradient=float(pg[-1]),
                    )
                )
    a.output.write_text(
        json.dumps(dict(status="numerical_only_no_accuracy_claim", rows=rows), indent=2)
    )


if __name__ == "__main__":
    main()
