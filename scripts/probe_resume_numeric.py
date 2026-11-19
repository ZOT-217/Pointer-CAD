"""Bounded real NURBS learning from immutable unified step0; persist every step."""

import argparse, json, time, math, random
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
from scripts.probe_pointer_pre500k import Study
from scripts.validate_unified import apply_role_overrides
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from models.crs_pointercad.unified import factory
from models.crs_pointercad.numeric_v2 import configure_integer_head, source_role
from models.crs_pointercad.training_v05 import _training_action_loss_certified
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.backbone_qwen35 import checkpoint_payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initialization", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--initial-evidence", type=Path)
    a = p.parse_args()
    assert 0 <= a.updates <= 100
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / "metrics.jsonl").exists()
    torch.set_num_threads(1)
    torch.manual_seed(20261102)
    random.seed(20261102)
    b = factory(a, torch.device("cuda:0"))
    m = b["model"]
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    overrides = dict(
        target_role_scales=dict(integer=1.0, weight=1.0, knot=10.0),
        feedback_role_scales=dict(knot=10.0),
    )
    m.unified_config["sketch"]["target_role_transforms"] = dict(
        knot="asinh", weight="log"
    )
    m.unified_config["sketch"]["integer_classes"] = 257
    apply_role_overrides(m, overrides)
    configure_integer_head(m, 257)
    study = Study(a, m, b["processor"], b["grammar"])
    rows = {}
    for split, records in study.manifest.items():
        rows[split] = []
        for r in records:
            s = json.load(open(r["selection"]["overlay"]))["supervision"]
            actions = [
                z["action_index"]
                for z in s["command"]["action_boundaries"]
                if "<nurbs>" in s["command"]["tokens"][z["start"] : z["end"]]
            ]
            assert actions, (r["identity"], "no NURBS in actual command")
            rows[split].append(
                dict(identity=r["identity"], action=actions[0], bucket="nurbs")
            )
    (a.output / "actions.json").write_text(json.dumps(rows, indent=2))
    (a.output / "config.json").write_text(json.dumps(m.unified_config, indent=2))
    study.emit(
        dict(
            phase="startup",
            initialization=b["metadata"]["initialization_id"],
            updates=a.updates,
            rows=rows,
            integer_classes=257,
            integer_initialization_seed=20261102,
        )
    )
    optimizer = torch.optim.AdamW(
        [v for v in m.parameters() if v.requires_grad], lr=1e-4
    )

    def forward(row, diagnostic=False, gradroles=False):
        it = study.item(row)
        kw = study.kwargs(it)
        out = m.forward_ragged(**kw)
        loss, met = _training_action_loss_certified(
            m,
            *it[:5],
            expected_version=V06,
            visual_features=it[5],
            forward_output=out,
            collect_metrics=False,
        )
        stats = {}
        if diagnostic:
            seq = it[0]
            bound = next(z for z in seq.action_boundaries if z.action_index == it[2])
            groups = defaultdict(list)
            for j, t in enumerate(seq.scalar_positions):
                if t.action_index != it[2]:
                    continue
                src = seq.scalar_sources[j]
                role = source_role(src)
                pos = t.model_position - bound.start + seq.conditioning_end
                target = out.scalar_predictions.new_tensor(
                    [seq.scalar_targets[j]], dtype=torch.float32
                )
                raw = out.scalar_predictions[0, pos].reshape(1).float()
                if role == "integer":
                    logits = (
                        m.numeric_integer_head(
                            out.hidden_states[0, pos].to(
                                m.numeric_integer_head.weight.dtype
                            )
                        )
                        .float()
                        .reshape(1, -1)
                    )
                    pred = logits.argmax(-1).float()
                    rloss = F.cross_entropy(logits, target.long())
                else:
                    pred = m.numeric_target_config.decode(raw, [role])
                    rloss = (
                        (raw - m.numeric_target_config.encode(target, [role]))
                        .square()
                        .mean()
                    )
                label = (
                    (
                        "radius"
                        if "radius" in src.get("json_path", "")
                        else "coordinates"
                    )
                    if role == "length"
                    else role
                )
                groups[label].append((rloss, pred[0], target[0]))
            for role, values in groups.items():
                rloss = torch.stack([v[0] for v in values]).mean()
                pred = torch.stack([v[1] for v in values])
                gt = torch.stack([v[2] for v in values])
                err = (pred - gt).abs()
                stats[role] = dict(
                    n=len(values),
                    loss=float(rloss.detach()),
                    mae=float(err.detach().mean()),
                    max_error=float(err.detach().max()),
                    finite=bool(torch.isfinite(pred).all()),
                    exact=float((pred == gt).float().mean()),
                )
                if gradroles:
                    params = (
                        list(m.numeric_heads.scalar.parameters())
                        + list(m.numeric_integer_head.parameters())
                        + list(m.numeric_encoder.parameters())
                    )
                    grads = torch.autograd.grad(
                        rloss, params, allow_unused=True, retain_graph=True
                    )
                    stats[role]["head_encoder_gradient_norm"] = math.sqrt(
                        sum(
                            float(g.float().square().sum())
                            for g in grads
                            if g is not None
                        )
                    )
        return loss, met, stats

    def evaluate(stage):
        m.eval()
        with torch.no_grad(), uvnet_bn_batch_stats(m, True):
            for split, rr in rows.items():
                for row in rr:
                    loss, met, stats = forward(row, True)
                    study.emit(
                        dict(
                            phase="eval",
                            stage=stage,
                            split=split,
                            **row,
                            loss=float(loss),
                            roles=stats,
                        )
                    )

    def save(step):
        payload = checkpoint_payload(m, list(b["grammar"]), global_step=step)
        payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, a.output / f"step{step}.pt")

    try:
        if a.initial_evidence:
            study.emit(
                dict(
                    phase="initial_reused",
                    path=str(a.initial_evidence),
                    reason="previous invocation completed initial evaluation, zero optimizer updates",
                )
            )
        else:
            evaluate("initial")
        for step in range(a.updates):
            start = time.monotonic()
            m.train()
            optimizer.zero_grad(set_to_none=True)
            row = rows["train"][step % len(rows["train"])]
            loss, met, stats = forward(row, step == 0, step == 0)
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            assert torch.isfinite(norm)
            optimizer.step()
            m.query_heads.clamp_parameters()
            study.emit(
                dict(
                    phase="optimizer",
                    step=step + 1,
                    **row,
                    loss=float(loss.detach()),
                    components={
                        k: float(met[k].detach())
                        for k in ["grammar", "scalar", "record", "pointer"]
                    },
                    gradient_norm=float(norm),
                    roles=stats,
                    seconds=time.monotonic() - start,
                )
            )
            del loss, met
            if (step + 1) % 20 == 0:
                save(step + 1)
        evaluate("final")
        save(a.updates)
        study.emit(dict(phase="complete", updates=a.updates))
    finally:
        study.close()


if __name__ == "__main__":
    main()
