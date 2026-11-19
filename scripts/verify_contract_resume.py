"""Load actual S2 model+grouped optimizer and execute one zero-update backward."""

import json, torch
from pathlib import Path
from types import SimpleNamespace
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.optimization import numeric_stability_optimizer
from models.crs_pointercad.numeric_v22 import require_operation_contract
from scripts.probe_pointer_pre500k import Study
from models.crs_pointercad.training_v05 import _training_action_loss_certified
from models.crs_pointercad.native_v05 import V06
from scripts.probe_v22_learning import gradient_groups

R = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")
out = R / "experiment/resume-check"
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
p = R / "experiment/S2/step66.pt"
s = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
m, labels, step = load_model(p, torch.device("cuda:0"))
require_operation_contract(m)
opt = numeric_stability_optimizer(
    m, state=s["optimizer"], numeric_factor=1, lora_factor=0.1
)
assert step == 66 and [g["lr"] for g in opt.param_groups] == [1e-4, 1e-5, 1e-4]
state = opt.state_dict()
assert len(state["state"]) == len(s["optimizer"]["state"])
for idx, values in s["optimizer"]["state"].items():
    for key in ["step", "exp_avg", "exp_avg_sq"]:
        assert torch.equal(values[key].cpu(), state["state"][idx][key].cpu())
torch.set_rng_state(s["rng_state"])
torch.cuda.set_rng_state(s["cuda_rng_state"])
m.language_model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
m.native_activation_checkpoint = True
args = SimpleNamespace(
    output=out,
    cohort=Path(
        "/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103/cohort"
    ),
)
study = Study(
    args,
    m,
    load_processor(m.configured_base_model),
    {v: i for i, v in enumerate(labels)},
)
try:
    m.train()
    opt.zero_grad(set_to_none=True)
    it = study.item(study.manifest["train"][0])
    forward = m.forward_ragged(**study.kwargs(it))
    loss, met = _training_action_loss_certified(
        m,
        *it[:5],
        expected_version=V06,
        visual_features=it[5],
        forward_output=forward,
        collect_metrics=False,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = gradient_groups(m)
    assert all(
        torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None
    )
    result = {
        "checkpoint": str(p),
        "global_step": step,
        "optimizer_updates_this_test": 0,
        "optimizer_states": len(state["state"]),
        "moment_and_step_exact_reload": True,
        "rng_restored": True,
        "groups": [
            {"name": g["name"], "lr": g["lr"], "parameters": len(g["params"])}
            for g in opt.param_groups
        ],
        "loss": float(loss.detach()),
        "gradients": grads,
        "finite": True,
    }
    (R / "metrics/resume-check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
finally:
    study.close()
