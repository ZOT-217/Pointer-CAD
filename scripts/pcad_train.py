"""Local single-device micro-overfit; never submits an ACP job."""

import argparse, io, json, time
from pathlib import Path
import torch
from PIL import Image
from scripts.mixed500k_asset_reader import read_bytes
from pcad_extended.model import build_model
from pcad_extended import CONTRACT
from pcad_extended.inputs import multimodal_inputs
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.sequence import POINTERCAD_SYSTEM_INSTRUCTION


def visual_inputs(processor, record, device):
    images = [
        Image.open(io.BytesIO(read_bytes(ref))).convert("RGB")
        for ref in record["assets"]["rgb"]
    ]
    messages = [
        {"role": "system", "content": POINTERCAD_SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": [
                *({"type": "image"} for _ in images),
                {"type": "text", "text": "Construct the CAD model."},
            ],
        },
    ]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[rendered], images=images, return_tensors="pt")
    slot = processor.tokenizer.encode(" ", add_special_tokens=False)
    if len(slot) != 1:
        raise ValueError("context_slot")
    inputs["input_ids"] = torch.cat((inputs["input_ids"], torch.tensor([slot])), 1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    return inputs.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]
    torch.manual_seed(cfg["seed"])
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "local CUDA unavailable; do not move this job to another CCI"
            )
        if "H100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("this configuration requires the confirmed single H100")
    model = build_model(cfg["model"], device, point_weights=cfg.get("point_weights"))
    model.pointer_weight = cfg.get("lambda_pointer", 1.0)
    model.train()
    processor = load_processor(cfg["model"])
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"]
    )
    records = []
    for path in cfg["records"]:
        root = Path(path)
        data = json.loads((root / "supervision.json").read_text())
        if data.get("contract") != CONTRACT:
            raise ValueError(
                "strict_supervision_required: run scripts.pcad_reencode_strict"
            )
        if data["split"] != "train" and not a.smoke:
            raise ValueError(
                "micro-overfit accepts training split only; nontraining records require --smoke (no optimizer updates)"
            )
        records.append(
            (
                root,
                data,
                (multimodal_inputs if cfg.get("point_weights") else visual_inputs)(
                    processor, data, device
                ),
            )
        )
    work = [
        (root, data, inputs, payload)
        for root, data, inputs in records
        for payload in [*data["actions"], data["end"]]
    ]
    if a.smoke and cfg.get("smoke_actions"):
        work = [work[i] for i in cfg["smoke_actions"]]

    def evaluate():
        model.eval()
        rows = []
        with torch.no_grad():
            for root, data, inputs, payload in work:
                snapshot = json.loads((root / payload["snapshot"]).read_text())
                loss, details = model.action_loss(
                    inputs, payload, snapshot, root / "native"
                )
                rows.append(
                    dict(
                        record_key=data["record_key"],
                        action_index=payload["action_index"],
                        operation=payload["operation"],
                        loss=float(loss),
                        value=float(details["value_loss"]),
                        pointer=float(details["pointer_loss"]),
                        **{
                            k: details[k]
                            for k in (
                                "token_correct",
                                "token_count",
                                "pointer_correct",
                                "pointer_events",
                            )
                        },
                    )
                )
        model.train()
        return rows

    if not a.smoke:
        initial = evaluate()
        (a.output / "evaluation-before.json").write_text(json.dumps(initial, indent=2))
        print(json.dumps({"evaluation_before": initial}), flush=True)
    steps = min(2, cfg["steps"]) if a.smoke else cfg["steps"]
    with (a.output / "metrics.jsonl").open("x") as log:
        for step in range(steps):
            root, data, inputs, payload = work[step % len(work)]
            snapshot = json.loads((root / payload["snapshot"]).read_text())
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss, details = model.action_loss(
                inputs, payload, snapshot, root / "native"
            )
            loss.backward()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_loss")
            gradients = {
                name: float(param.grad.norm())
                for name, param in model.named_parameters()
                if param.grad is not None
                and name
                in ("value_head.weight", "pointer_head.weight", "feedback.weight")
            }
            if not a.smoke:
                optimizer.step()
            row = {
                "step": step,
                "operation": payload["operation"],
                "loss": float(loss.detach()),
                "value": float(details["value_loss"].detach()),
                "pointer": float(details["pointer_loss"].detach()),
                "pointer_events": details["pointer_events"],
                "gradients": gradients,
                "seconds": time.monotonic() - started,
                "optimizer_step": not a.smoke,
                "action_index": payload["action_index"],
                **{
                    k: details[k]
                    for k in ("token_correct", "token_count", "pointer_correct")
                },
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    if not a.smoke:
        final = evaluate()
        (a.output / "evaluation-after.json").write_text(json.dumps(final, indent=2))
        print(json.dumps({"evaluation_after": final}), flush=True)
        trained = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        torch.save(
            {
                "format": "pcad-extended-v1.1",
                "contract": CONTRACT,
                "config": cfg,
                "model": {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                    if k in trained
                    or not k.startswith(("backbone.", "point_conditioner.encoder."))
                },
            },
            a.output / "microfit.pt",
        )


if __name__ == "__main__":
    main()
