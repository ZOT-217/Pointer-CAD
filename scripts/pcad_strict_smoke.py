"""One CPU-only real RGB+PC/PCAD forward-backward, no optimizer or CAD replay."""

import argparse
import json
import time
from pathlib import Path
import torch
from pcad_extended import CONTRACT
from pcad_extended.model import build_model
from pcad_extended.inputs import multimodal_inputs
from models.crs_pointercad.backbone_qwen35 import load_processor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--action", type=int, default=1)
    p.add_argument("--model", required=True)
    p.add_argument("--point-weights", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261107)
    started = time.monotonic()
    record = json.loads(a.record.read_text())
    if record.get("contract") != CONTRACT:
        raise ValueError("strict_supervision_required")
    inputs = multimodal_inputs(load_processor(a.model), record, "cpu")
    print(
        json.dumps(
            {
                "event": "inputs",
                "positions": inputs["input_ids"].shape[1],
                "point_tokens": inputs["point_count"],
                "points": len(inputs["point_cloud"].coord),
            }
        ),
        flush=True,
    )
    model = build_model(
        a.model, "cpu", gradient_checkpointing=True, point_weights=a.point_weights
    )
    model.train()
    assert not model.point_conditioner.encoder.training
    assert all(p.device.type == "cpu" for p in model.parameters())
    print(
        json.dumps({"event": "model_loaded", "seconds": time.monotonic() - started}),
        flush=True,
    )
    root = a.record.parent
    payload = record["actions"][a.action]
    snapshot = json.loads((root / payload["snapshot"]).read_text())
    loss, details = model.action_loss(
        inputs, payload, snapshot, root / "native", return_details=True
    )
    assert torch.isfinite(loss)
    loss.backward()
    norms = {}
    for group in (
        "lora",
        "feature_projector",
        "coordinate_projector",
        "value_head",
        "pointer_head",
        "feedback",
    ):
        values = [
            p.grad.float().square().sum()
            for n, p in model.named_parameters()
            if group in n and p.grad is not None
        ]
        assert values and all(torch.isfinite(v) for v in values), group
        norms[group] = float(torch.stack(values).sum().sqrt())
        assert norms[group] > 0, group
    assert all(p.grad is None for p in model.point_conditioner.encoder.parameters())
    report = {
        "device": "cpu",
        "record_key": record["record_key"],
        "action": a.action,
        "loss": float(loss.detach()),
        "value_loss": float(details["value_loss"].detach()),
        "pointer_loss": float(details["pointer_loss"].detach()),
        "gradient_norms": norms,
        "rgb_views": len(inputs["image_grid_thw"]),
        "points": len(inputs["point_cloud"].coord),
        "point_tokens": inputs["point_count"],
        "prefix_positions": inputs["input_ids"].shape[1],
        "action_tokens": len(payload["value_ids"]),
        "pointer_events": details["pointer_events"],
        "normalization": record["normalization"]["global"],
        "optimizer_updates": 0,
        "seconds": time.monotonic() - started,
    }
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
