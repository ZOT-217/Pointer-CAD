import torch
from models.crs_pointercad.optimization import numeric_stability_optimizer


def test_resume_groups_preserve_moments_and_unique_parameters():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.numeric_heads = torch.nn.Module()
            self.numeric_heads.scalar = torch.nn.Linear(2, 1)
            self.numeric_encoder = torch.nn.Linear(2, 2)
            self.lora_probe = torch.nn.Linear(2, 1)
            self.grammar = torch.nn.Linear(2, 1)

    m = M()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    loss = sum(p.square().sum() for p in m.parameters())
    loss.backward()
    opt.step()
    old = opt.state_dict()
    new = numeric_stability_optimizer(m, state=old)
    assert [g["lr"] for g in new.param_groups] == [1e-4, 1e-5, 1e-4]
    assert all(
        torch.equal(new.state[p]["exp_avg"], opt.state[p]["exp_avg"])
        for p in m.parameters()
    )
    resumed = numeric_stability_optimizer(m, state=new.state_dict())
    assert all(
        torch.equal(resumed.state[p]["exp_avg_sq"], new.state[p]["exp_avg_sq"])
        for p in m.parameters()
    )
    assert sum(len(g["params"]) for g in resumed.param_groups) == len(
        list(m.parameters())
    )
