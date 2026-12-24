"""PCAD adapters for the existing B+ Batch2 optimizer-update implementation."""

from importlib.metadata import version, PackageNotFoundError
import torch
from torch import nn


def fast_path_status(*, required=False):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    names = (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    )
    status = {name: getattr(qwen, name, None) is not None for name in names}
    status["available"] = all(status.values())
    status["packages"] = {}
    for name in (
        "torch",
        "transformers",
        "triton",
        "flash-linear-attention",
        "fla-core",
        "causal-conv1d",
    ):
        try:
            status["packages"][name] = version(name)
        except PackageNotFoundError:
            status["packages"][name] = None
    if required and not status["available"]:
        raise RuntimeError("Qwen_fast_path_required:" + str(status))
    return status


def action_size(item):
    inputs, payload, snapshot, _ = item
    # Bank keys are already materialized metadata. Counting all typed candidates
    # is conservative relative to the old face/edge/loose-edge guard.
    return (
        inputs["input_ids"].shape[1]
        + snapshot.get("extra_tokens", len(snapshot.get("action_history", ())))
        + len(payload["value_ids"]),
        sum(len(bank) for bank in snapshot["candidate_banks"].values()),
    )


class ActionLossModule(nn.Module):
    """Same wrapper contract as pointer_v05_ddp.ActionLossModule.

    Detached summaries stay on the GPU until the end of the optimizer update.
    All trainable forward work, including ragged batching, is inside DDP.
    """

    def __init__(self, model, *, collect_metrics=False):
        super().__init__()
        self.model = model
        self.collect_metrics = collect_metrics
        self.details = []
        self.recovery = None

    def idle(self):
        loss, _ = self.model(inputs=None)
        return loss.reshape(1)

    def compute(self, items):
        if len(items) == 2:
            return self.model(actions=items, collect_metrics=self.collect_metrics)
        loss, detail = self.model(*items[0], collect_metrics=self.collect_metrics)
        return loss.reshape(1), [detail]

    def forward(
        self,
        inputs=None,
        payload=None,
        snapshot=None,
        native_root=None,
        *,
        actions=None,
        action=None,
    ):
        items = (
            actions
            if actions is not None
            else [(inputs, payload, snapshot, native_root)]
            if inputs is not None
            else []
        )
        if not items:
            return self.idle()
        if self.recovery is not None:
            # The scheduler supplies the exact prepared objects. DDP may
            # recursively copy CPU metadata dictionaries while relocating args.
            items = self.recovery.current_group
            losses, details = self.recovery.forward(items)
        else:
            losses, details = self.compute(items)
        self.details.extend(
            {k: v.detach() if torch.is_tensor(v) else v for k, v in row.items()}
            for row in details
        )
        return losses

    def reset(self):
        self.details.clear()

    def totals(self):
        device = self.model.value_head.weight.device
        rows = [
            torch.stack(
                [
                    torch.as_tensor(row.get(k, 0), device=device, dtype=torch.float64)
                    for k in (
                        "value_loss",
                        "pointer_loss",
                        "token_correct",
                        "token_count",
                        "pointer_correct",
                        "pointer_events",
                    )
                ]
            )
            for row in self.details
        ]
        return torch.stack(rows).sum(0).cpu().tolist() if rows else [0.0] * 6
