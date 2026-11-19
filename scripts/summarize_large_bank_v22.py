import json
from pathlib import Path
from collections import Counter
import numpy as np

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
D = R / "experiment/large-bank-P1-02"
a = np.load(D / "full-bank-evidence.npz")
keys = json.load(open(D / "candidate-keys.json"))
owners = np.array([k["owner"] for k in keys])
em = a["embeddings"]
em = em / np.linalg.norm(em, axis=-1, keepdims=True)
targets = a["targets"]
scores = a["scores"]
same_ranks = []
same_nearest = []
different_nearest = []
same_graph = []
delta = a["graph_delta"]
norm = np.linalg.norm(delta, axis=-1, keepdims=True)
dn = delta / np.maximum(norm, 1e-12)
gt_owner = owners[targets[0]]
first_owner = owners[scores[0].argmax()]


def quant(v):
    return dict(
        zip(
            ["min", "p25", "p50", "p75", "p90", "p95", "max"],
            np.quantile(v, [0, 0.25, 0.5, 0.75, 0.9, 0.95, 1]).tolist(),
        )
    )


for i, t in enumerate(targets):
    same = owners == owners[t]
    same[t] = False
    other = owners != owners[t]
    sim = em @ em[t]
    same_nearest.append(float(sim[same].max()))
    different_nearest.append(float(sim[other].max()))
    same_ranks.append(int((scores[i, same] > scores[i, t]).sum()) + 1)
    gsim = dn @ dn[t]
    same_graph.append(float(gsim[same].max()))
q = scores[:, owners == gt_owner].copy()
q[~np.isfinite(q)] = np.nan
# Temporal score correlation on common unmasked negatives, no GT filter applied.
neg = np.ones(len(keys), bool)
neg[targets] = False
q = scores[:, neg]
q = q - q.mean(-1, keepdims=True)
q = q / np.linalg.norm(q, axis=-1, keepdims=True)
querycos = (q[1:] * q[:-1]).sum(-1)
result = dict(
    target_owner=gt_owner,
    first_prediction_owner=first_owner,
    owner_bank=int((owners == gt_owner).sum()),
    first_owner_correct=first_owner == gt_owner,
    GT_within_owner_rank=quant(same_ranks),
    GT_nearest_same_owner_cosine=quant(same_nearest),
    GT_nearest_other_owner_cosine=quant(different_nearest),
    GT_graph_context_nearest_same_owner_cosine=quant(same_graph),
    successive_query_negative_score_correlation=quant(querycos),
    unique_teacher_prefix_argmax=len(set(scores.argmax(-1).tolist())),
    full_bank_evidence=str(D / "full-bank-evidence.npz"),
    limitations="Single existing stress case. Within-owner ranks are descriptive, not a new filtering experiment or GT-driven deployed filter. Same-owner prefix is legal only after a decoded first EDGE; no active-only rule added.",
)
(R / "metrics/large-bank-supplement.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
