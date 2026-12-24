"""Bounded real-assets/real-model validation; never invokes the full trainer."""

import argparse
import json
import time
from pathlib import Path

import torch

from cadquery_baseline.data import programs as data
from cadquery_baseline.conditioning import image_point
from cadquery_baseline.data.records import record_key
from cadquery_baseline.run_io import write_json
from cadquery_baseline.training.distributed import rng_state, restore_rng
from cadquery_baseline.model import build, load_adapter
from cad_backbones import qwen35 as backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text())
    torch.manual_seed(config["seed"])
    processor = backbone.load_processor(config["model"])
    rows = json.loads(args.records.read_text())
    selected = [
        next(r for r in rows if r["source"] == source and r["split"] == "train")
        for source in ("zero2cad", "cadquarry", "cadevolve")
    ]
    batches, evidence = [], []
    disabled = {**config, "pointcloud": {"enabled": False}}
    for row in selected:
        baseline, before = data.encode(processor, row, config["max_length"])
        same, _ = image_point.encode(processor, row, disabled)
        assert baseline.keys() == same.keys() and all(
            torch.equal(v, same[k]) for k, v in baseline.items()
        )
        batch, stats = image_point.encode(processor, row, config)
        target = batch["labels"][batch["labels"] != -100]
        assert torch.equal(target, baseline["labels"][baseline["labels"] != -100])
        assert target[-1] == processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert (batch["labels"][:, : stats["prompt_tokens"]] == -100).all()
        assert (
            int(batch["point_count"]) == 128 and batch["image_grid_thw"].shape[0] == 8
        )
        batches.append(batch)
        evidence.append(
            {
                "key": record_key(row),
                **stats,
                "points": len(batch["point_coord"]),
                "bbox_extent_m": (
                    batch["point_coord"].amax(0) - batch["point_coord"].amin(0)
                ).tolist(),
            }
        )
        print(json.dumps({"event": "real_assets_encoded", **evidence[-1]}), flush=True)
    index = min(range(len(batches)), key=lambda i: batches[i]["input_ids"].shape[1])
    batch = {k: v.to(args.device) for k, v in batches[index].items()}
    start = time.monotonic()
    model = build(config, args.device)
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"]
    )
    print(
        json.dumps({"event": "model_loaded", "seconds": time.monotonic() - start}),
        flush=True,
    )
    loss = model(**batch, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    groups = {"lora": [], "feature_projector": [], "coordinate_projector": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert (
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
            ), name
            group = next(k for k in groups if k in name)
            groups[group].append(float(parameter.grad.float().square().sum()))
        else:
            assert parameter.grad is None, name
    norms = {k: sum(values) ** 0.5 for k, values in groups.items()}
    assert all(v > 0 for v in norms.values())
    print(
        json.dumps(
            {
                "event": "backward_passed",
                "loss": float(loss.detach()),
                "gradient_norms": norms,
            }
        ),
        flush=True,
    )
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0
    )
    optimizer.step()
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {
        n: v.detach().cpu().clone() for n, v in model.state_dict().items() if n in names
    }
    payload = {
        "format": image_point.FORMAT,
        "model": state,
        "optimizer": optimizer.state_dict(),
        "config": config,
        "step": 1,
        "rng_by_rank": [rng_state(torch.device(args.device))],
    }
    path = args.output / "smoke.pt"
    torch.save(payload, path)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.zero_()
    saved = torch.load(path, map_location="cpu", weights_only=False)
    load_adapter(model, saved)
    reloaded_optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"]
    )
    reloaded_optimizer.load_state_dict(saved["optimizer"])
    assert all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in state.items())
    assert len(reloaded_optimizer.state) == len(optimizer.state)
    restore_rng(saved["rng_by_rank"][0], torch.device(args.device))
    assert torch.equal(torch.get_rng_state(), saved["rng_by_rank"][0]["torch"])
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    model.model.language_model.gradient_checkpointing_disable()
    baseline, _ = data.encode(processor, selected[index], config["max_length"])
    baseline = {k: v.to(args.device) for k, v in baseline.items()}
    prefix = int(batch["point_start"])
    missing = {
        **baseline,
        "point_start": torch.tensor(prefix, device=args.device),
        "point_count": torch.tensor(0, device=args.device),
    }
    with torch.no_grad():
        plain = model.qwen(**baseline, use_cache=False).loss
        fallback = model(**missing, use_cache=False).loss
    assert torch.equal(plain, fallback), (plain, fallback)
    # Actual cache prefill and two decode steps; no GT assets enter this path.
    inputs, count = image_point.prompt(processor, selected[index], config, 2)
    inputs = {k: v.to(args.device) for k, v in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=processor.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            pad_token_id=processor.tokenizer.pad_token_id,
            use_cache=True,
            past_key_values=backbone.new_hybrid_cache(model),
        )
    report = {
        "device": args.device,
        "samples": evidence,
        "model": config["model"],
        "loss": float(loss.detach()),
        "gradient_norms": norms,
        "projector_parameters": sum(
            p.numel() for p in model.pointcloud.parameters() if p.requires_grad
        ),
        "total_trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "encoder_parameters": sum(
            p.numel() for p in model.pointcloud.encoder.parameters()
        ),
        "projected_hidden_dimension": model.pointcloud.hidden_size,
        "prompt_mask_and_complete_target": True,
        "disabled_batch_identical": True,
        "missing_cloud_loss_bitwise_identical": True,
        "checkpoint_reload": True,
        "optimizer_and_rng_reload": True,
        "generation_new_tokens": generated.shape[1] - inputs["input_ids"].shape[1],
        "point_tokens_generation": count,
        "seconds": time.monotonic() - start,
        "full_training_launched": False,
    }
    write_json(args.output / "result.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
