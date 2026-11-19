"""Zero-update algebraic drift attribution at identical ordinary-Sketch sites."""

import json, torch
from pathlib import Path
from types import SimpleNamespace
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.numeric_v22 import enable_operation_contract
from scripts.probe_pointer_pre500k import Study
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats

R = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")
out = R / "experiment/drift-attribution"
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
old = Path(
    "/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103/experiments/joint-03/step48.pt"
)
m, labels, _ = load_model(old, torch.device("cuda:0"))
enable_operation_contract(m)
m.language_model.gradient_checkpointing_disable()
a = SimpleNamespace(
    output=out,
    cohort=Path(
        "/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103/cohort"
    ),
)
study = Study(
    a, m, load_processor(m.configured_base_model), {x: i for i, x in enumerate(labels)}
)
row = study.manifest["train"][0]
observations = {}
try:
    for name, path in [
        ("initial", old),
        ("S0", R / "experiment/S0/step60.pt"),
        ("S1", R / "experiment/S1/step60.pt"),
    ]:
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        m.load_state_dict(saved["model"], strict=False)
        del saved
        m.eval()
        with torch.no_grad(), uvnet_bn_batch_stats(m, True):
            it = study.item(row)
            outp = m.forward_ragged(**study.kwargs(it))
            seq = it[0]
            b = next(
                x for x in seq.action_boundaries if x.action_index == row["action"]
            )
            ix = [
                i
                for i, t in enumerate(seq.scalar_positions)
                if t.action_index == row["action"]
                and seq.scalar_sources[i]["v22"]["role"] == "signed_length"
            ]
            positions = [
                seq.scalar_positions[i].model_position - b.start + seq.conditioning_end
                for i in ix
            ]
            h = outp.hidden_states[0, positions].float().cpu()
            w = m.numeric_heads.scalar.weight.detach().float().cpu().clone()
            bias = m.numeric_heads.scalar.bias.detach().float().cpu().clone()
            observations[name] = (h, w, bias)
            del outp
    h0, w0, b0 = observations["initial"]
    result = {}
    for name, (h, w, b) in observations.items():
        own = (h @ w.T + b) * 0.1
        direct = (h0 @ (w - w0).T + (b - b0)) * 0.1
        hidden = ((h - h0) @ w0.T) * 0.1
        interaction = ((h - h0) @ (w - w0).T) * 0.1
        total = own - (h0 @ w0.T + b0) * 0.1
        assert torch.allclose(total, direct + hidden + interaction, atol=1e-5)
        result[name] = {
            "coordinate_mean_m": float(own.mean()),
            "hidden_norm_mean": float(h.norm(dim=-1).mean()),
            "weight_norm": float(w.norm()),
            "head_delta_at_fixed_initial_hidden_mean_m": float(direct.mean()),
            "hidden_delta_at_fixed_initial_head_mean_m": float(hidden.mean()),
            "interaction_mean_m": float(interaction.mean()),
            "total_delta_mean_m": float(total.mean()),
        }
    result["scope"] = (
        "Same sites/eval inputs; head vs hidden algebra decomposition, not a separate learning ablation. Hidden includes LoRA and numeric feedback effects. Zero optimizer updates."
    )
    (R / "metrics/drift-attribution.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
finally:
    study.close()
