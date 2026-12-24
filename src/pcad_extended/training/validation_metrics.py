"""Teacher-forced diagnostics. Aggregate sums/counts, never averages of ranks."""

import torch
from pcad_extended.representation.grammar import LABELS, POINTER_TOKENS, TOKEN_ID

POINTER_NAMES = {
    TOKEN_ID[token]: kind.lower() for kind, token in POINTER_TOKENS.items()
}


class ValidationMetrics:
    def __init__(self):
        # All ranks, including idle ranks, must reduce in exactly this order.
        names = [
            "loss/action_name",
            "loss/structural",
            "loss/numeric",
            "action_top3_accuracy",
            "end/terminal_probability",
            "end/unfinished_probability",
            "numeric/invalid_rate",
            "numeric/mae_bins",
            "numeric/within_5_bins",
            "depth/invalid_rate",
            "depth/greedy_mae_bins",
            "depth/max_bin_rate",
            "pointer/multiple",
            "pointer/over_32",
            *("pointer/" + name for name in POINTER_NAMES.values()),
        ]
        self.groups = {name: [0.0, 0] for name in names}

    def add(self, ids, active, metrics):
        def record(name, total, count=1):
            pair = self.groups[name]
            pair[0] += total
            pair[1] += count

        # Transfer only per-token scalars, never the full vocabulary or candidate tensors.
        pred = metrics["token_predictions"].tolist()
        losses = metrics["token_losses"].tolist()
        record("loss/action_name", losses[0])
        record("action_top3_accuracy", ids[0] in metrics["first_top3"].tolist())
        if active:
            name = "terminal" if ids[0] == TOKEN_ID["<em>"] else "unfinished"
            record(f"end/{name}_probability", float(metrics["end_probability"]))
        for i in range(1, len(ids)):
            if ids[i] < len(LABELS):
                record("loss/structural", losses[i])
                continue
            record("loss/numeric", losses[i])
            invalid = pred[i] < len(LABELS)
            error = abs(pred[i] - ids[i])
            record("numeric/invalid_rate", invalid)
            record("numeric/within_5_bins", not invalid and error <= 5)
            if not invalid:
                record("numeric/mae_bins", error)
            if i == metrics["depth_position"]:
                record("depth/invalid_rate", invalid)
                record("depth/max_bin_rate", pred[i] == len(LABELS) + 1023)
                if not invalid:
                    record("depth/greedy_mae_bins", error)
        for label, size, hit in metrics["pointer_hits"]:
            record("pointer/" + POINTER_NAMES[label], hit)
            if size > 1:
                record("pointer/multiple", hit)
            if size > 32:
                record("pointer/over_32", hit)

    def reduce(self, distributed):
        totals = iter(
            distributed.sum([x for pair in self.groups.values() for x in pair])
        )
        result = {}
        for name in self.groups:
            total, count = next(totals), int(next(totals))
            result[name] = dict(
                sum=total, count=count, mean=total / count if count else None
            )
        return result


@torch.no_grad()
def module_gradients(model):
    """Sample the synchronized gradients left by the optimizer update on rank zero."""
    groups = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if "lora_" in name:
            module = "lora"
        elif name.startswith("geometry.spatial."):
            module = "spatial_mlp"
        elif name.startswith("entity_prefix."):
            module = name.rsplit(".", 1)[0].split(".")[1]
        else:
            module = name.split(".")[0]
        groups.setdefault(module, []).append(param.grad.detach().float().norm())
    return {name: float(torch.stack(norms).norm()) for name, norms in groups.items()}
