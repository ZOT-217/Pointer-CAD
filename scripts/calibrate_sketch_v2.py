#!/usr/bin/env python3
"""Fixed two-minibatch gradient probe; optional <=8 optimizer steps, no weight writes."""

import argparse
import json
from pathlib import Path
import sys
import time
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoProcessor
from scripts.infer_pointer_v06 import load_model
from scripts.pointer_v05_scaleup_common import MODEL
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.sequence import Stage2QwenCollator
from models.crs_pointercad.sketch_v2 import VERSION, compile_sketch_v2
from models.crs_pointercad.numeric_v2 import enable_numeric_v2, NumericFeedbackConfig
from models.crs_pointercad.training_v05 import training_action_loss_v06


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--optimizer-steps", type=int, default=0)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if not 0 <= a.optimizer_steps <= 8:
        p.error("optimizer probe is limited to 8 steps")
    torch.set_num_threads(2)
    torch.manual_seed(20261102)
    dev = torch.device("cuda:0")
    s = json.loads(a.selection.read_text())
    s["_index_path"] = a.selection
    s["_overlay_root"] = Path(s["overlay_root"])
    selected = ["sample-28426", "sample-07578"]
    s["development_records"] = [
        r for r in s["development_records"] if r["identity"][1] in selected
    ]
    assert len(s["development_records"]) == 2
    corpus = CertifiedPointerV06Corpus(s, split="development")
    model, labels, step = load_model(a.checkpoint, dev)
    assert step == 62502
    enable_numeric_v2(model, NumericFeedbackConfig(length_scale=0.1))
    model.eval()  # gradients enabled; identical dropout-free conditions for each scale
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    grammar = {t: i for i, t in enumerate(labels)}
    prepared = []
    for ident, record in corpus.records.items():
        images = corpus.images.images_for(ident)
        old = {**record.supervision, "images": images}
        v2 = compile_sketch_v2(record.supervision)
        v2["images"] = images
        seqs = {}
        vis = None
        for name, data, version in [("legacy", old, None), ("v2", v2, VERSION)]:
            col = Stage2QwenCollator(
                processor, grammar_vocabulary=grammar, sketch_version=version
            )
            seq = col(data)
            if vis is None:
                with torch.no_grad():
                    vis = model.encode_visual(seq.pixel_values, seq.image_grid_thw)
            seqs[name] = (seq, data, vis)
        for action in [0, 3] if ident[1] == "sample-28426" else [0, 2]:
            state, brep = corpus.state_for(ident, action)
            prepared.append((ident, action, state, brep, seqs))
    groups = {
        "scalar_head": list(model.numeric_heads.scalar.parameters()),
        "record_head": list(model.numeric_heads.records.parameters()),
        "shared_lora": [
            p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad
        ],
        "numeric_encoder": list(model.numeric_encoder.parameters()),
    }
    params = [p for values in groups.values() for p in values]
    offsets = {}
    index = 0
    for name, values in groups.items():
        offsets[name] = (index, index + len(values))
        index += len(values)
    captured = {}
    model.numeric_heads.register_forward_hook(
        lambda module, args, output: captured.update(scalar=output[0], record=output[1])
    )
    results = []
    for setting, scale in [("legacy", None), ("v2", 0.025), ("v2", 0.05), ("v2", 0.1)]:
        if scale:
            model.numeric_encoder.config = NumericFeedbackConfig(length_scale=scale)
        for minibatch in range(2):
            losses = []
            metrics = []
            numeric = []
            embedding_norms = []
            identities = []
            role_errors = {}
            for ident, action, state, brep, seqs in prepared[
                2 * minibatch : 2 * minibatch + 2
            ]:
                seq, sup, vis = seqs[setting]
                loss, met = training_action_loss_v06(
                    model, seq, sup, action, state, brep, visual_features=vis
                )
                losses.append(loss)
                metrics.append(met)
                identities.append({"identity": ident, "action": action})
                boundary = next(
                    b for b in seq.action_boundaries if b.action_index == action
                )
                for target, source, gt in zip(
                    seq.scalar_positions, seq.scalar_sources, seq.scalar_targets
                ):
                    if target.action_index != action:
                        continue
                    pos = target.model_position - boundary.start + seq.conditioning_end
                    kind = source["kind"]
                    path = source["json_path"]
                    role = (
                        (
                            "radius"
                            if "radius" in path
                            else "coordinates"
                            if ".profile_curves[" in path
                            else "length"
                        )
                        if kind == "LENGTH"
                        else kind.lower()
                    )
                    role_errors.setdefault(role, []).append(
                        captured["scalar"][pos].float() - gt
                    )
                for target, source in zip(
                    seq.structured_record_positions, seq.structured_record_targets
                ):
                    if (
                        target.action_index != action
                        or source["record_type"] != "FRAME3"
                    ):
                        continue
                    pos = target.model_position - boundary.start + seq.conditioning_end
                    pred = captured["record"]["FRAME3"][pos, :3].float()
                    gt = pred.new_tensor([c["value"] for c in source["components"][:3]])
                    role_errors.setdefault("frame_origin", []).extend(
                        (pred - gt).unbind()
                    )
                if scale:
                    slots = [
                        z for z in seq.numeric_feedback if z["action_index"] == action
                    ]
                    with torch.no_grad():
                        em = model.numeric_encoder(
                            [z["value"] for z in slots],
                            [z["numeric_role"] for z in slots],
                        )
                        embedding_norms.extend(em.float().norm(dim=-1).cpu().tolist())
                    numeric.extend(
                        {
                            "role": z["numeric_role"],
                            "z": z["value"]
                            / model.numeric_encoder.config.scale(z["numeric_role"]),
                        }
                        for z in slots
                    )
            components = {
                k: torch.stack([m[k].to(dev) for m in metrics]).mean()
                for k in ["scalar", "record", "grammar", "pointer"]
            }
            role_tensors = {k: torch.stack(v) for k, v in role_errors.items()}
            for role, errors in role_tensors.items():
                components["role/" + role] = errors.square().mean()
            row = {
                "setting": setting,
                "length_scale": scale,
                "minibatch": minibatch,
                "examples": identities,
                "losses": {k: float(v.detach()) for k, v in components.items()},
                "gradients": {},
                "scalar_statistics": [m["scalar_channels"] for m in metrics],
                "record_statistics": [m["record_stats"] for m in metrics],
                "role_mae": {
                    k: {
                        "components": v.numel(),
                        "mae_si": float(v.detach().abs().mean()),
                        "mae_mm": float(v.detach().abs().mean() * 1000)
                        if k in ("coordinates", "radius", "length", "frame_origin")
                        else None,
                    }
                    for k, v in role_tensors.items()
                },
            }
            for name, value in components.items():
                grads = torch.autograd.grad(
                    value, params, allow_unused=True, retain_graph=True
                )
                assert all(g is None or bool(torch.isfinite(g).all()) for g in grads)
                row["gradients"][name] = {
                    key: math.sqrt(
                        sum(
                            float(g.float().square().sum())
                            for g in grads[start:end]
                            if g is not None
                        )
                    )
                    for key, (start, end) in offsets.items()
                }
            assert all(bool(torch.isfinite(v)) for v in components.values())
            if scale:
                row["embedding_norm"] = {
                    "mean": sum(embedding_norms) / len(embedding_norms),
                    "max": max(embedding_norms),
                }
                row["feedback_distribution"] = {
                    role: {
                        "count": len(z),
                        "min": min(z),
                        "max": max(z),
                        "abs_p95": float(torch.tensor(z).abs().quantile(0.95)),
                    }
                    for role in sorted({n["role"] for n in numeric})
                    if (z := [n["z"] for n in numeric if n["role"] == role])
                }
            if scale == 0.1:
                row["loss_diagnostics"] = {}
                for weight in [1.0, 2.0, 4.0]:
                    value = components["scalar"] * weight
                    grads = torch.autograd.grad(
                        value, params, allow_unused=True, retain_graph=True
                    )
                    row["loss_diagnostics"][str(weight)] = {
                        key: math.sqrt(
                            sum(
                                float(g.float().square().sum())
                                for g in grads[start:end]
                                if g is not None
                            )
                        )
                        for key, (start, end) in offsets.items()
                    }
                # Identical predictions/reduction; normalized residual coefficient is scale^2.
                row["normalized_residual_equivalence"] = {
                    "residual_scale": 0.05,
                    "coefficients": [0.0025, 0.005, 0.01],
                    "equivalent_si_coefficients": [1, 2, 4],
                    "verification": "unit-test gradient equality; no feedback-scale change",
                }
            row["finite"] = True
            results.append(row)
            (a.output / "calibration-results.json").write_text(
                json.dumps(
                    {
                        "checkpoint": str(a.checkpoint),
                        "step": step,
                        "base_model": str(MODEL),
                        "hidden_dim": model.hidden_dim,
                        "optimizer_steps": 0,
                        "new_encoder_seed": 20261102,
                        "results": results,
                    },
                    indent=2,
                )
            )
            print(
                setting, scale, minibatch, row["losses"], row["gradients"], flush=True
            )
            del components, losses, metrics, loss, met, value, grads
    optimizer_results = []
    if a.optimizer_steps:
        model.numeric_encoder.config = NumericFeedbackConfig(length_scale=0.1)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=1e-4
        )
        for step_index in range(a.optimizer_steps):
            optimizer.zero_grad(set_to_none=True)
            ident, action, state, brep, seqs = prepared[(step_index % 2) * 2]
            seq, sup, vis = seqs["v2"]
            loss, met = training_action_loss_v06(
                model, seq, sup, action, state, brep, visual_features=vis
            )
            loss.backward()
            assert all(
                p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in model.parameters()
            )
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            entry = {
                "step": step_index + 1,
                "identity": ident,
                "action": action,
                "loss": float(loss.detach()),
                "scalar_loss": float(met["scalar"].detach()),
                "grammar_loss": float(met["grammar"].detach()),
                "gradient_norm_before_clip": float(norm),
                "finite": True,
            }
            optimizer_results.append(entry)
            print("optimizer", entry, flush=True)
        (a.output / "optimizer-probe.json").write_text(
            json.dumps(
                {
                    "steps": optimizer_results,
                    "feedback_scale": 0.1,
                    "lr": 1e-4,
                    "weights_saved": False,
                    "scope": "repeated training examples only; not generalization",
                },
                indent=2,
            )
        )
    print("Completed bounded probe.", flush=True)


if __name__ == "__main__":
    main()
