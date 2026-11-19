"""One real high-domain NURBS minibatch; compare existing linear and recovered asinh targets."""

import argparse, json, math
from pathlib import Path
import torch
from scripts.probe_pointer_pre500k import Study
from scripts.validate_unified import apply_role_overrides
from models.crs_pointercad.unified import factory
from models.crs_pointercad.numeric_v2 import (
    NumericTargetConfig,
    source_role,
    configure_integer_head,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initialization", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    b = factory(a, torch.device("cuda:0"))
    m = b["model"]
    m.unified_config["sketch"]["target_role_transforms"] = dict(
        knot="asinh", weight="log"
    )
    apply_role_overrides(
        m,
        dict(
            target_role_scales=dict(knot=10.0, weight=1.0, integer=1.0),
            feedback_role_scales=dict(knot=10.0),
        ),
    )
    configure_integer_head(m)
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    study = Study(a, m, b["processor"], b["grammar"])
    row = dict(
        identity=[
            "cadevolve-100k",
            "cadevolve-100k-2e055e959667967a4b6b400e",
            "000",
            "v000",
        ],
        action=0,
    )
    it = study.item(row)
    m.train()
    kw = study.kwargs(it)
    out = m.forward_ragged(**kw)
    seq = it[0]
    bound = next(x for x in seq.action_boundaries if x.action_index == 0)
    pred = []
    gt = []
    roles = []
    for j, t in enumerate(seq.scalar_positions):
        if t.action_index != 0:
            continue
        pred.append(
            out.scalar_predictions[
                0, t.model_position - bound.start + seq.conditioning_end
            ]
        )
        gt.append(seq.scalar_targets[j])
        roles.append(source_role(seq.scalar_sources[j]))
    pred = torch.stack(pred).float()
    gt = pred.new_tensor(gt)
    target = m.numeric_target_config
    linear = NumericTargetConfig("T1", target.role_scales)
    params = list(m.numeric_heads.scalar.parameters()) + list(
        m.numeric_encoder.parameters()
    )
    result = dict(
        identity=row["identity"],
        action=0,
        updates=0,
        initialization=b["metadata"]["initialization_id"],
        gradient_scope="scalar output head + NumericEncoder, per-role mean losses",
        roles={},
    )
    for role in ["knot", "length", "weight"]:
        ids = [i for i, r in enumerate(roles) if r == role]
        idx = torch.tensor(ids, device=pred.device)
        x = pred[idx]
        y = gt[idx]
        rr = [role] * len(ids)
        metrics = {}
        for name, cfg in (
            [("recovered", target), ("linear_reference", linear)]
            if role == "knot"
            else [("recovered", target)]
        ):
            loss = (x - cfg.encode(y, rr)).square().mean()
            grad = torch.autograd.grad(
                loss, params, allow_unused=True, retain_graph=True
            )
            metrics[name] = dict(
                loss=float(loss.detach()),
                gradient_norm=math.sqrt(
                    sum(float(g.float().square().sum()) for g in grad if g is not None)
                ),
            )
        result["roles"][role] = dict(
            n=len(ids), GT_min=float(y.min()), GT_max=float(y.max()), **metrics
        )
    (a.output / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    study.close()


if __name__ == "__main__":
    main()
