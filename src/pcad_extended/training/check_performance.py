"""Bounded real-data GPU check; never launches formal training or rewrites data."""

import argparse, json, time, gc
from pathlib import Path
from copy import deepcopy
import torch
from pcad_extended.networks.model import build_model
from pcad_extended.conditioning.inputs import multimodal_inputs
from pcad_extended.training.performance import fast_path_status, action_size
from pcad_extended.training.batching import ActionBatchPolicy, group_actions
from pcad_extended.networks.qwen35 import load_processor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--point-weights", required=True)
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modality", choices=["image", "image-point"], required=True)
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if torch.cuda.mem_get_info()[0] < 20 * 1024**3:
        raise RuntimeError("bounded_check_needs_20GiB_free")
    torch.set_num_threads(1)
    torch.manual_seed(20261103)
    report = {
        "modality": a.modality,
        "fast_path": fast_path_status(required=True),
        "training_started": False,
    }
    model = build_model(
        a.model,
        "cuda",
        point_weights=a.point_weights if a.modality == "image-point" else None,
        native_bf16=True,
        require_fast_path=True,
    )
    model.train()
    processor = load_processor(a.model)
    calls = {"vision": 0, "point": 0}

    def counter(name):
        def hook(*args):
            calls[name] += 1

        return hook

    model.backbone.model.visual.register_forward_hook(counter("vision"))
    if hasattr(model, "point_conditioner"):
        model.point_conditioner.encoder.register_forward_hook(counter("point"))

    def record(rid):
        root = a.overlay / "records/train" / rid
        r = json.loads((root / "supervision.json").read_text())
        r["assets"] = {
            "rgb": [
                {"path": str(a.assets / rid / f"view_{i:02d}.png"), "view_index": i}
                for i in range(8)
            ],
            "pointcloud_surface": {"path": str(a.assets / rid / "points.npz")},
        }
        inputs = multimodal_inputs(
            processor, r, "cuda", use_point=a.modality == "image-point"
        )
        model.encode_conditioning(inputs)

        def item(ai):
            payload = r["actions"][ai]
            snapshot = json.loads((root / payload["snapshot"]).read_text())
            return inputs, payload, snapshot, root / "native"

        return item

    item = record("000003")
    items = [item(i) for i in range(4)]
    report["positions"] = [action_size(x)[0] for x in items]
    buffers = {
        n: b.detach().clone()
        for n, b in model.named_buffers()
        if n.startswith("geometry.")
    }

    def restore_buffers():
        with torch.no_grad():
            for n, b in model.named_buffers():
                if n in buffers:
                    b.copy_(buffers[n])

    def run(groups):
        restore_buffers()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        began = time.monotonic()
        losses = []
        for group in groups:
            loss, _ = model(actions=group, collect_metrics=False)
            (loss.sum() / len(items)).backward()
            losses.extend(loss.detach().float().cpu().tolist())
        torch.cuda.synchronize()
        return losses, time.monotonic() - began

    policy = ActionBatchPolicy(2, 2304, 1024)
    groups, reasons = group_actions(items, policy, size_fn=action_size)
    report["groups"] = [len(g) for g in groups]
    report["fallback"] = reasons
    # Warm kernels before reporting timing. The cache contains no trainable graph.
    print("warmup", a.modality, flush=True)
    run(groups)
    single, single_seconds = run([[x] for x in items])
    single_grads = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    batched, batched_seconds = run(groups)
    dot = aa = bb = 0.0
    for n, p in model.named_parameters():
        if n in single_grads:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("missing_or_nonfinite_gradient:" + n)
            x = single_grads[n].float()
            y = p.grad.float()
            dot += float((x * y).sum())
            aa += float(x.square().sum())
            bb += float(y.square().sum())
    cosine = dot / (aa * bb) ** 0.5
    torch.testing.assert_close(
        torch.tensor(single), torch.tensor(batched), rtol=0.02, atol=0.02
    )
    if cosine < 0.98:
        raise RuntimeError("batch_gradient_direction_mismatch:" + str(cosine))
    report.update(
        single_losses=single,
        batched_losses=batched,
        single_seconds=single_seconds,
        batched_seconds=batched_seconds,
        gradient_cosine=cosine,
        frozen_encoder_calls=dict(calls),
    )
    del single_grads
    # Verify BF16 Native against the existing FP32 path on the same real actions.
    model.native_bf16_autocast = False
    fp32, fp32_seconds = run(groups)
    model.native_bf16_autocast = True
    torch.testing.assert_close(
        torch.tensor(fp32), torch.tensor(batched), rtol=0.05, atol=0.05
    )
    report.update(native_fp32_losses=fp32, native_fp32_seconds=fp32_seconds)
    if hasattr(model, "point_conditioner"):
        if any(
            p.grad is not None for p in model.point_conditioner.encoder.parameters()
        ):
            raise RuntimeError("frozen_encoder_gradient")
        for module in (
            model.point_conditioner.feature_projector,
            model.point_conditioner.coordinate_projector,
        ):
            if not any(
                p.grad is not None and bool(p.grad.abs().sum() > 0)
                for p in module.parameters()
            ):
                raise RuntimeError("projector_missing_gradient")
    if a.long:
        model.zero_grad(set_to_none=True)
        long_item = record("005892")(8)
        model.native_bf16_autocast = True
        loss, details = model(*long_item, collect_metrics=False)
        loss.backward()
        if not torch.isfinite(loss) or any(
            not torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        ):
            raise RuntimeError("long_action_nonfinite")
        report["long_action"] = {
            "positions": action_size(long_item)[0],
            "loss": float(loss.detach()),
            "target_tokens": details["token_count"],
        }
    report.update(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), status="passed"
    )
    (a.output / f"{a.modality}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
