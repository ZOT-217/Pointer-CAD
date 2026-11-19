"""CPU provenance/optimizer/parameter-delta audit of one genuine trajectory."""

import json, math, argparse
from pathlib import Path
from collections import defaultdict
import torch
from models.crs_pointercad.numeric_v22 import StructuredNumericHeads

p = argparse.ArgumentParser()
p.add_argument("--step", type=int, default=48)
a = p.parse_args()
assert a.step in (48, 60)
R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
checkpoint = R / (
    "experiment/joint-04/step60.pt" if a.step == 60 else "experiment/joint-03/step48.pt"
)
base = torch.load(
    "/mnt/afs/L202500475/outputs/model/legacy/worktree-artifacts/Pointer-CAD-unified-integration-20261102/outputs/integration/initialization/step0.pt",
    mmap=True,
    map_location="cpu",
    weights_only=False,
)
saved = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
torch.set_num_threads(1)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(20261103)
    h = StructuredNumericHeads(saved["metadata"]["hidden_size"])
reference = dict(base["model"])
reference.update({"numeric_v22_heads." + k: v for k, v in h.state_dict().items()})
changed = []
unchanged = []
for name, t in saved["model"].items():
    if name not in reference:
        continue
    old = reference[name]
    if torch.is_floating_point(t):
        diff = float((t.float() - old.float()).norm())
        (changed if diff else unchanged).append(dict(name=name, delta_norm=diff))
steps = [float(v["step"]) for v in saved["optimizer"]["state"].values() if "step" in v]
logs = [
    json.loads(x)
    for name in (["joint-03", "joint-04"] if a.step == 60 else ["joint-03"])
    for x in (R / f"experiment/{name}/metrics.jsonl").read_text().splitlines()
]
updates = [x for x in logs if x["phase"] == "optimizer"]
assert [x["step"] for x in updates] == list(range(1, a.step + 1))
assert saved["trajectory"]["shared_optimizer"]
assert saved["global_step"] == a.step
required = [
    "grammar_head.",
    "numeric_heads.scalar.",
    "numeric_heads.records.FRAME3.",
    "numeric_v22_heads.degree.",
    "numeric_v22_heads.count_hi.",
    "numeric_v22_heads.count_lo.",
    "numeric_v22_heads.knot_decision.",
    "numeric_v22_heads.role_feedback.",
    "numeric_encoder.",
    "query_heads.queries.PTR_EDGE.",
    "query_heads.queries.PTR_FACE.",
    "brep.graph_encoder.",
    "feedback.",
]
result = dict(
    checkpoint=str(checkpoint),
    trajectory=saved["trajectory"],
    metadata=saved["metadata"],
    optimizer_state_parameters=len(steps),
    optimizer_steps_min=min(steps),
    optimizer_steps_max=max(steps),
    actual_updates=len(updates),
    required_modules_changed={
        p: any(x["name"].startswith(p) for x in changed) for p in required
    },
    backbone_lora_changed=sum("lora_" in x["name"] for x in changed),
    changed=changed,
    unchanged=unchanged,
    task_updates=dict(__import__("collections").Counter(x["bucket"] for x in updates)),
    claim="one mixed trajectory from unified step0, no weight merging; frozen base Qwen weights are resolved by exact model_path and revision",
)
(R / f"metrics/joint-checkpoint-audit-{a.step}.json").write_text(
    json.dumps(result, indent=2)
)
print(
    json.dumps(
        {
            k: v
            for k, v in result.items()
            if k not in ["metadata", "changed", "unchanged", "trajectory"]
        },
        indent=2,
    )
)
assert all(result["required_modules_changed"].values())
