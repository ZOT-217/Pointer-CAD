"""Single full-bank historical P1 forward; observational scores/embedding audit."""

import argparse, json, time
from pathlib import Path
from collections import Counter
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.probe_pointer_pre500k import Study
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from models.crs_pointercad.candidates import CandidateBank


def quant(x):
    t = torch.as_tensor(x, dtype=torch.float32)
    return dict(
        zip(
            ["min", "p25", "p50", "p75", "p90", "p95", "max"],
            t.quantile(t.new_tensor([0, 0.25, 0.5, 0.75, 0.9, 0.95, 1])).tolist(),
        )
    )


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
    study = Study(
        a,
        m,
        load_processor(m.configured_base_model),
        {s: i for i, s in enumerate(labels)},
    )
    row = next(
        r for r in study.manifest["stress"] if r["identity"][1] == "sample-67380"
    )
    start = time.monotonic()
    try:
        with torch.no_grad(), uvnet_bn_batch_stats(m, True):
            it = study.item(row)
            kw = study.kwargs(it)
            out = m.forward_ragged(**kw)
            specs = out.pointer_specs_by_example[0]
            bank = out.candidate_banks_by_example[0][0]
            assert len(bank) == 20445
            em = bank.embeddings().float()
            normal = F.normalize(em, dim=-1)
            keys = [str(e.external_key) for e in bank]
            owners = [e.external_key.owner for e in bank]
            active = [it[3].body_version_registry.get(o).active for o in owners]
            targets = [s["target_index"] for s in specs]
            gt = set(targets)
            gtowners = Counter(owners[i] for i in gt)
            ownercounts = Counter(owners)
            graphdelta = torch.stack(
                [
                    e.legal_metadata.get("selection_graph_feedback", e.embedding)
                    - e.legal_metadata.get("selection_base_feedback", e.embedding)
                    for e in bank
                ]
            ).float()
            rawbank = CandidateBank.build(
                bank.pointer_type,
                [
                    replace(e, embedding=e.embedding - graphdelta[i])
                    for i, e in enumerate(bank)
                ],
            )
            rows = []
            scores = []
            rawhits = []
            top1 = []
            for i, (s, x) in enumerate(zip(specs, out.pointer_logits)):
                target = s["target_index"]
                v = torch.isfinite(x)
                ranks = torch.argsort(torch.argsort(x, descending=True)) + 1
                remaining = gt - set(targets[:i])
                rankvalues = [int(ranks[j]) for j in remaining]
                raw = (
                    m.query_heads.score(
                        out.hidden_states[0, s["position"]], rawbank, bank.pointer_type
                    )
                    .float()
                    .masked_fill(~v, -torch.inf)
                )
                rawhits.append(int(raw.argmax()) == target)
                top1.append(int(x.argmax()))
                scores.append(x.cpu().numpy())
                rows.append(
                    dict(
                        slot=i,
                        target_index=target,
                        target_key=keys[target],
                        target_rank=int(ranks[target]),
                        remaining_gt_ranks=rankvalues,
                        valid=int(v.sum()),
                        remaining=len(remaining),
                        score_std=float(x[v].std()),
                        target_score=float(x[target]),
                        best_score=float(x.max()),
                        score_graph_delta_max=float((raw[v] - x[v]).abs().max()),
                        raw_local_score_target_rank=int((raw > raw[target]).sum()) + 1,
                        raw_graph_argmax_equal=int(raw.argmax()) == int(x.argmax()),
                    )
                )
            torch.manual_seed(17)
            sample = torch.randperm(len(bank), device=em.device)[:512]
            sim = normal[sample] @ normal.T
            sim[torch.arange(len(sample), device=em.device), sample] = -torch.inf
            nearest = sim.max(-1).values
            targetsim = normal[targets] @ normal.T
            targetsim[
                torch.arange(len(targets), device=em.device),
                torch.tensor(targets, device=em.device),
            ] = -torch.inf
            np.savez_compressed(
                a.output / "full-bank-evidence.npz",
                scores=np.stack(scores),
                embeddings=em.cpu().numpy(),
                graph_delta=graphdelta.cpu().numpy(),
                targets=np.array(targets),
                sample_rows=sample.cpu().numpy(),
            )
            result = dict(
                identity=row["identity"],
                action=row["action"],
                checkpoint=str(a.checkpoint),
                updates=step,
                bank=len(bank),
                selection_slots=len(specs),
                unique_GT=len(gt),
                owner_counts=dict(ownercounts),
                GT_owner_counts=dict(gtowners),
                active_candidates=sum(active),
                historical_candidates=len(active) - sum(active),
                GT_active=sum(active[i] for i in gt),
                GT_historical=sum(not active[i] for i in gt),
                GT_rank=quant([r["target_rank"] for r in rows]),
                strict_hit1=sum(r["target_rank"] == 1 for r in rows) / len(rows),
                strict_hit5=sum(r["target_rank"] <= 5 for r in rows) / len(rows),
                local_score_without_graph_hit1=sum(rawhits) / len(rows),
                graph_score_delta=quant([r["score_graph_delta_max"] for r in rows]),
                graph_feedback_norm=quant(graphdelta.norm(dim=-1).cpu()),
                candidate_embedding_norm=quant(em.norm(dim=-1).cpu()),
                sample512_nearest_cosine=quant(nearest.cpu()),
                GT_nearest_cosine=quant(targetsim.max(-1).values.cpu()),
                slots=rows,
                seconds=time.monotonic() - start,
                scope="one historical P1 full-bank teacher-prefix audit; local score graph subtraction is not retraining or a full feedback ablation",
            )
            (a.output / "candidate-keys.json").write_text(
                json.dumps(
                    [
                        dict(index=i, key=k, owner=o, active=ac, GT=i in gt)
                        for i, (k, o, ac) in enumerate(zip(keys, owners, active))
                    ],
                    indent=2,
                )
            )
            (a.output / "diagnostic.json").write_text(json.dumps(result, indent=2))
            print(
                json.dumps({k: v for k, v in result.items() if k != "slots"}),
                flush=True,
            )
    finally:
        study.close()


if __name__ == "__main__":
    main()
