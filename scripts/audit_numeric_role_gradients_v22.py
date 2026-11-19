"""No-update role gradient diagnostics on two existing real actions."""

import argparse, json, math
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.probe_pointer_pre500k import Study
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from models.crs_pointercad.numeric_v22 import scalar_objective
from models.crs_pointercad.numeric_v2 import source_role


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    m, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    m.eval()
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    study = Study(
        a,
        m,
        load_processor(m.configured_base_model),
        {s: i for i, s in enumerate(labels)},
    )
    rows = [study.manifest["train"][0], study.manifest["train"][4]]
    result = []
    try:
        for row in rows:
            with uvnet_bn_batch_stats(m, True):
                it = study.item(row)
                seq = it[0]
                out = m.forward_ragged(**study.kwargs(it))
                b = next(x for x in seq.action_boundaries if x.action_index == it[2])
                ix = [
                    i
                    for i, t in enumerate(seq.scalar_positions)
                    if t.action_index == it[2]
                ]
                positions = [
                    seq.scalar_positions[i].model_position
                    - b.start
                    + seq.conditioning_end
                    for i in ix
                ]
                sources = [seq.scalar_sources[i] for i in ix]
                target = out.scalar_predictions.new_tensor(
                    [seq.scalar_targets[i] for i in ix]
                )
                raw = out.scalar_predictions[0, positions].float()
                hs = out.hidden_states[0, positions]
                old = [source_role(s) for s in sources]
                losses, _ = scalar_objective(
                    m,
                    raw,
                    hs,
                    target,
                    sources,
                    (raw - m.numeric_target_config.encode(target, old)).square(),
                    m.numeric_target_config.decode(raw, old),
                )
                roles = defaultdict(list)
                for j, s in enumerate(sources):
                    roles[s["v22"]["role"]].append(j)
                ps = (
                    list(m.numeric_heads.scalar.parameters())
                    + list(m.numeric_v22_heads.parameters())
                    + list(m.numeric_encoder.parameters())
                )
                nscalar = len(list(m.numeric_heads.scalar.parameters()))
                stats = {}
                vectors = {}
                for role, offsets in roles.items():
                    loss = losses[offsets].mean()
                    grads = torch.autograd.grad(
                        loss, ps, allow_unused=True, retain_graph=True
                    )
                    vector = torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g)
                            .detach()
                            .float()
                            .flatten()
                            for p, g in zip(ps[:nscalar], grads[:nscalar])
                        ]
                    )
                    vectors[role] = vector
                    stats[role] = dict(
                        n=len(offsets),
                        loss=float(loss.detach()),
                        shared_scalar_gradient_norm=float(vector.norm()),
                        all_numeric_gradient_norm=math.sqrt(
                            sum(
                                float(g.detach().float().square().sum())
                                for g in grads
                                if g is not None
                            )
                        ),
                        weighted_gradient_norm_in_scalar_mean=float(vector.norm())
                        * len(offsets)
                        / len(ix),
                    )
                cosine = {
                    f"{left}/{right}": float(F.cosine_similarity(x[None], y[None]))
                    for left, x in vectors.items()
                    for right, y in vectors.items()
                    if left < right and x.norm() > 0 and y.norm() > 0
                }
                entry = dict(
                    **row,
                    checkpoint=str(a.checkpoint),
                    updates=step,
                    optimizer_updates=0,
                    roles=stats,
                    shared_scalar_gradient_cosines=cosine,
                )
                result.append(entry)
                print(json.dumps(entry), flush=True)
                del it, out, losses, loss
            (a.output / "results.json").write_text(json.dumps(result, indent=2))
    finally:
        study.close()


if __name__ == "__main__":
    main()
