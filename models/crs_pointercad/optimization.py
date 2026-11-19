"""Explicit AdamW groups for the frozen mixed-task stability configuration."""

import torch


def numeric_stability_optimizer(
    model, *, state=None, numeric_factor=1.0, lora_factor=0.1
):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    numeric = {
        id(p)
        for n, p in named
        if n.startswith(("numeric_heads.scalar.", "numeric_encoder."))
    }
    lora = {id(p) for n, p in named if "lora_" in n}
    subsets = {
        "scalar_encoder": [p for n, p in named if id(p) in numeric],
        "lora": [p for n, p in named if id(p) in lora],
        "other": [p for n, p in named if id(p) not in numeric | lora],
    }
    if state is not None and len(state["param_groups"]) == 1:
        optimizer = torch.optim.AdamW([p for n, p in named], lr=1e-4)
        optimizer.load_state_dict(state)
    elif state is not None:
        groups = []
        for group in state["param_groups"]:
            name = group["name"]
            ps = (
                [p for n, p in named if id(p) not in numeric]
                if name == "other" and len(state["param_groups"]) == 2
                else subsets[name]
            )
            if len(ps) != len(group["params"]):
                raise ValueError("optimizer group architecture differs")
            groups.append({"params": ps, "name": name})
        optimizer = torch.optim.AdamW(groups, lr=1e-4)
        optimizer.load_state_dict(state)
    else:
        optimizer = torch.optim.AdamW([p for n, p in named], lr=1e-4)
    # Preserve all moment states. Re-group only the same Parameter identities.
    base = {
        k: v
        for k, v in optimizer.param_groups[0].items()
        if k not in ("params", "name", "lr")
    }
    optimizer.param_groups = []
    for name, factor in [
        ("scalar_encoder", numeric_factor),
        ("lora", lora_factor),
        ("other", 1.0),
    ]:
        optimizer.add_param_group(
            {**base, "params": subsets[name], "name": name, "lr": 1e-4 * factor}
        )
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for n, p in named}:
        raise ValueError("duplicate or missing trainable parameters")
    return optimizer
