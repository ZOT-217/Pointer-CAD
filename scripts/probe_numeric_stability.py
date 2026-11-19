"""Bounded fresh-step0 numeric or genuinely mixed joint trajectory."""

import argparse, json, time, random, math
from pathlib import Path
from collections import defaultdict
import torch
from scripts.probe_pointer_pre500k import Study, setup, VARIANTS
from scripts.validate_unified import apply_role_overrides
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from models.crs_pointercad.unified import factory
from models.crs_pointercad.numeric_v22 import (
    attach_v22,
    scalar_objective,
    decode_site,
    enable_operation_contract,
)
from models.crs_pointercad.numeric_v2 import source_role
from models.crs_pointercad.training_v05 import _training_action_loss_certified
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.backbone_qwen35 import checkpoint_payload


def gradient_groups(model):
    result = defaultdict(lambda: dict(norm_squared=0.0, parameters_with_gradient=0))
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        group = (
            "gnn"
            if n.startswith("brep.graph_encoder.")
            else "numeric_v22"
            if "numeric_v22_heads" in n
            else "numeric_encoder"
            if "numeric_encoder" in n
            else "numeric"
            if "numeric_heads" in n
            else "pointer"
            if "query_heads" in n
            else "grammar"
            if "grammar" in n
            else "backbone"
            if "lora_" in n
            else "other"
        )
        result[group]["norm_squared"] += float(p.grad.detach().float().square().sum())
        result[group]["parameters_with_gradient"] += 1
    return {
        k: dict(
            norm=math.sqrt(v["norm_squared"]),
            parameters_with_gradient=v["parameters_with_gradient"],
        )
        for k, v in result.items()
    }


def numeric_metrics(model, it, out):
    seq = it[0]
    bound = next(z for z in seq.action_boundaries if z.action_index == it[2])
    indices = [i for i, t in enumerate(seq.scalar_positions) if t.action_index == it[2]]
    if not indices:
        return {}, []
    positions = [
        seq.scalar_positions[i].model_position - bound.start + seq.conditioning_end
        for i in indices
    ]
    raw = out.scalar_predictions[0, positions].float()
    hidden = out.hidden_states[0, positions]
    sources = [seq.scalar_sources[i] for i in indices]
    targets = raw.new_tensor([seq.scalar_targets[i] for i in indices])
    old = [source_role(s) for s in sources]
    losses, pred = scalar_objective(
        model,
        raw,
        hidden,
        targets,
        sources,
        (raw - model.numeric_target_config.encode(targets, old)).square(),
        model.numeric_target_config.decode(raw, old),
    )
    groups = defaultdict(list)
    details = []
    previous = {}
    for j, s in enumerate(sources):
        ctx = dict(s["v22"])
        role = ctx["role"]
        label = (
            (
                "cp_count"
                if s.get("component") == "control_points_count"
                else "knot_count"
                if s.get("component") == "knots_count"
                else "other_count"
            )
            if role == "count"
            else role
        )
        path = s.get("json_path", "")
        decoded = float(pred[j])
        error = None
        if role in ("knot_initial", "knot_step"):
            key = path.rsplit("[", 1)[0]
            if role == "knot_step":
                ctx["previous"] = previous[key]
            try:
                decoded, _ = decode_site(model, hidden[j], raw[j], ctx)
                previous[key] = decoded
            except (ValueError, OverflowError) as e:
                error = str(e)
                decoded = None
        entry = dict(
            role=role,
            label=label,
            path=path,
            minimum=ctx.get("minimum", 0),
            repeat_target=ctx.get("decision"),
            component=s.get("component"),
            parameter_role=ctx.get("parameter_role"),
            target=float(targets[j]),
            prediction=float(pred[j]),
            sequential_knot_prediction=decoded if role.startswith("knot_") else None,
            loss=float(losses[j]),
            decode_error=error,
        )
        groups[label].append(entry)
        details.append(entry)
    stats = {}
    for role, items in groups.items():
        errors = [abs(v["prediction"] - v["target"]) for v in items]
        stats[role] = dict(
            n=len(items),
            mae=sum(errors) / len(errors),
            max_error=max(errors),
            exact=sum(x == 0 for x in errors) / len(errors),
            loss=sum(v["loss"] for v in items) / len(items),
            finite=all(math.isfinite(v["prediction"]) for v in items),
        )
        if role.startswith("positive_"):
            stats[role]["positive_validity"] = sum(
                v["prediction"] > 0 and math.isfinite(v["prediction"]) for v in items
            ) / len(items)
        if role in ("knot_initial", "knot_step"):
            stats[role]["sequential_mae"] = sum(
                abs(v["sequential_knot_prediction"] - v["target"])
                for v in items
                if v["sequential_knot_prediction"] is not None
            ) / max(1, sum(v["sequential_knot_prediction"] is not None for v in items))
            stats[role]["decode_errors"] = sum(
                v["decode_error"] is not None for v in items
            )
    return stats, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initialization", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--mode", choices=["numeric", "joint"], default="numeric")
    p.add_argument("--rows", type=Path)
    p.add_argument("--code-commit", required=True)
    p.add_argument("--initial-evidence", type=Path)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--numeric-lr-factor", type=float, default=1.0)
    p.add_argument("--backbone-lr-factor", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=6)
    a = p.parse_args()
    assert 0 < a.updates <= 20
    assert a.numeric_lr_factor in (1.0, 0.1)
    assert a.backbone_lr_factor in (1.0, 0.1)
    import os, subprocess

    a.code_commit = subprocess.check_output(
        ["git", "rev-parse", a.code_commit],
        env=dict(
            os.environ,
            GIT_CONFIG_GLOBAL="/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103/gitconfig",
        ),
        text=True,
    ).strip()
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / "metrics.jsonl").exists()
    torch.set_num_threads(1)
    torch.manual_seed(20261103)
    random.seed(20261103)
    saved_resume = None
    if a.resume:
        from scripts.infer_pointer_v06 import load_model
        from models.crs_pointercad.backbone_qwen35 import load_processor

        saved_resume = torch.load(
            a.resume, map_location="cpu", weights_only=False, mmap=True
        )
        m, labels, start_step = load_model(a.resume, torch.device("cuda:0"))
        bundle = dict(
            model=m,
            grammar={x: i for i, x in enumerate(labels)},
            processor=load_processor(m.configured_base_model),
            metadata=saved_resume["metadata"],
        )
        assert (
            saved_resume["trajectory"]["mode"] == a.mode
            and saved_resume["trajectory"]["shared_optimizer"]
        )
    else:
        bundle = factory(a, torch.device("cuda:0"))
        start_step = 0
    m = bundle["model"]
    apply_role_overrides(
        m,
        dict(
            target_role_scales=dict(integer=1.0, weight=1.0, knot=10.0),
            feedback_role_scales=dict(knot=10.0),
        ),
    )
    attach_v22(m)
    enable_operation_contract(m)
    setup(m, VARIANTS["P1"])
    m.pointer_topology = True
    m.unified_config["pointer"]["topology_eligibility"] = True
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    study = Study(a, m, bundle["processor"], bundle["grammar"])
    if a.rows:
        rows = json.load(open(a.rows))
    else:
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
                rows[split].append(
                    dict(identity=r["identity"], action=actions[0], bucket="nurbs")
                )
    (a.output / "actions.json").write_text(json.dumps(rows, indent=2))
    (a.output / "config.json").write_text(json.dumps(m.unified_config, indent=2))
    study.emit(
        dict(
            phase="startup",
            mode=a.mode,
            initialization=bundle["metadata"]["initialization_id"],
            code_commit=a.code_commit,
            updates_requested=a.updates,
            optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.01),
            rows=rows,
        )
    )
    from models.crs_pointercad.optimization import numeric_stability_optimizer

    if saved_resume is not None:
        assert saved_resume["trajectory"]["rows"] == rows
    optimizer = numeric_stability_optimizer(
        m,
        state=saved_resume["optimizer"] if saved_resume else None,
        numeric_factor=a.numeric_lr_factor,
        lora_factor=a.backbone_lr_factor,
    )
    if saved_resume is not None:
        if "rng_state" in saved_resume:
            torch.set_rng_state(saved_resume["rng_state"])
            torch.cuda.set_rng_state(saved_resume["cuda_rng_state"])
        study.emit(
            dict(
                phase="resume",
                checkpoint=str(a.resume),
                start_step=start_step,
                same_optimizer_moments=True,
                rng="restored" if "rng_state" in saved_resume else "seed20261103",
            )
        )
        del saved_resume
    study.emit(
        dict(
            phase="optimizer_groups",
            groups=[
                {k: v for k, v in g.items() if k != "params"}
                | dict(parameters=len(g["params"]))
                for g in optimizer.param_groups
            ],
        )
    )
    scalar_initial = {
        n: p.detach().clone()
        for n, p in m.named_parameters()
        if n.startswith("numeric_heads.scalar.")
    }

    def forward(row):
        it = study.item(row)
        out = m.forward_ragged(**study.kwargs(it))
        loss, met = _training_action_loss_certified(
            m,
            *it[:5],
            expected_version=V06,
            visual_features=it[5],
            forward_output=out,
            collect_metrics=False,
        )
        return it, out, loss, met

    def evaluate(stage):
        m.eval()
        with torch.no_grad(), uvnet_bn_batch_stats(m, True):
            for split, rr in rows.items():
                for row in rr:
                    it, out, loss, met = forward(row)
                    stats, detail = numeric_metrics(m, it, out)
                    stem = f"{stage}-{split}-{row['identity'][1]}-{row['action']}"
                    (a.output / (stem + "-numeric.json")).write_text(
                        json.dumps(detail, indent=2)
                    )
                    study.emit(
                        dict(
                            **{**row, "split": split},
                            phase="eval",
                            stage=stage,
                            loss=float(loss),
                            roles=stats,
                            details=stem + "-numeric.json",
                        )
                    )

    def save(step):
        payload = checkpoint_payload(m, list(bundle["grammar"]), global_step=step)
        payload.update(
            optimizer=optimizer.state_dict(),
            trajectory=dict(
                mode=a.mode,
                initialization=bundle["metadata"]["initialization_id"],
                code_commit=a.code_commit,
                rows=rows,
                updates=step,
                optimizer=f"AdamW base lr=0.0001 scalar_encoder_factor={a.numeric_lr_factor} lora_factor={a.backbone_lr_factor} weight_decay=0.01",
                shared_optimizer=True,
                resume_from=str(a.resume) if a.resume else None,
            ),
        )
        payload["rng_state"] = torch.get_rng_state()
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
        torch.save(payload, a.output / f"step{step}.pt")
        study.emit(
            dict(phase="checkpoint", step=step, path=str(a.output / f"step{step}.pt"))
        )

    try:
        if a.initial_evidence:
            study.emit(
                dict(
                    phase="initial_evidence_reused",
                    path=str(a.initial_evidence),
                    note="prior invocation initial evaluation; zero optimizer updates; heldout not repeated",
                )
            )
        else:
            evaluate("initial")
        for step in range(start_step, start_step + a.updates):
            start = time.monotonic()
            m.train()
            optimizer.zero_grad(set_to_none=True)
            row = rows["train"][step % len(rows["train"])]
            it, out, loss, met = forward(row)
            assert torch.isfinite(loss)
            loss.backward()
            groups = gradient_groups(m)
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
                    gradients=groups,
                    seconds=time.monotonic() - start,
                )
            )
            del loss, met, it, out
            delta = {
                n: float((p.detach() - scalar_initial[n]).float().norm())
                for n, p in m.named_parameters()
                if n in scalar_initial
            }
            study.emit(
                dict(phase="scalar_update", step=step + 1, delta_from_initial=delta)
            )
            if (step + 1 - start_step) % a.eval_every == 0:
                evaluate(f"step{step + 1}")
        save(start_step + a.updates)
        study.emit(
            dict(
                phase="complete", updates=start_step + a.updates, new_updates=a.updates
            )
        )
    finally:
        study.close()


if __name__ == "__main__":
    main()
