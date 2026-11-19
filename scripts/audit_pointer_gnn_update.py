#!/usr/bin/env python3
"""CPU Native alignment/update audit with fixed synthetic queries; NOT accuracy."""

import argparse, json
from pathlib import Path
import torch
from torch.nn import functional as F
from models.crs_pointercad.model import CRSExpandedPointerCAD
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.selection import remaining_set_loss
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(173)
    s = json.loads((a.cohort / "selection.json").read_text())
    r = next(r for r in s["development_records"] if r["identity"][1] == "sample-11628")
    c = CertifiedPointerV06Corpus(dict(s, records=[r]), split="train")
    identity = tuple(r["identity"])
    state, brep = c.state_for(identity, 5)
    model = CRSExpandedPointerCAD(
        hidden_dim=16, use_native_brep=True, edge_owner_context=True
    ).eval()
    saved = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(
        {
            n: t
            for n, t in saved["model"].items()
            if n.startswith(("brep.", "encoders.", "edge_owner_context."))
            and n in model.state_dict()
            and model.state_dict()[n].shape == t.shape
        },
        strict=False,
    )
    del saved
    initial = {n: t.clone() for n, t in model.state_dict().items()}
    q = F.normalize(torch.randn(128), dim=0)
    targets = [
        p
        for p in c.records[identity].supervision["pointer_targets"]
        if p["action_index"] == 5
    ]
    target = targets[0]["target_index"]
    adj = []
    for edge, (i, j) in zip(brep.edge_keys, brep.face_adjacency):
        adj.append(edge.owner == brep.face_keys[i].owner == brep.face_keys[j].owner)
    results = []
    for name, scale in [("G0", 0.0), ("G1", 0.1), ("G2", 0.01)]:
        model.load_state_dict(initial)
        model.gnn_candidate_context = name != "G0"
        model.gnn_context_scale = scale
        model.eval()
        model.zero_grad(set_to_none=True)
        # CPU supports GRU backward in eval; no dropout or BN drift between arms.
        for module in model.brep.modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                module.train()
        maps = model._native_maps([state], [brep])[0]
        bank = model.candidate_view(state, PointerType.EDGE, native_maps=maps)
        logits = F.normalize(bank.embeddings(), dim=-1) @ q * 14.2857
        positive = torch.arange(len(bank)) == target
        loss, _ = remaining_set_loss(
            [logits], [positive], [torch.ones_like(positive)], [False]
        )
        before = {
            n: p.clone().detach()
            for n, p in model.named_parameters()
            if n.startswith("brep.graph_encoder.")
        }
        opt = torch.optim.AdamW(
            [p for n, p in model.named_parameters() if n in before], lr=1e-4
        )
        loss.backward()
        stats = {
            n: dict(grad_norm=float(p.grad.norm()) if p.grad is not None else None)
            for n, p in model.named_parameters()
            if n in before
        }
        opt.step()
        for n, p in model.named_parameters():
            if n in stats:
                stats[n].update(
                    delta_norm=float((p.detach() - before[n]).norm()),
                    optimizer_step=int(opt.state.get(p, {}).get("step", 0)),
                )
        results.append(
            dict(
                variant=name,
                loss=float(loss),
                parameters=stats,
                logits=logits.detach().tolist(),
                graph_keys=len(maps[3]) if len(maps) == 4 else 0,
                mapped_edges=sum(e.external_key in maps[3] for e in bank)
                if len(maps) == 4
                else 0,
            )
        )
    a.output.write_text(
        json.dumps(
            dict(
                status="CPU connectivity/update only; fixed synthetic query; no accuracy evidence",
                identity=list(identity),
                bank=len(bank),
                faces=len(brep.face_keys),
                edges=len(brep.edge_keys),
                adjacency_pairs=len(adj),
                owner_consistent=all(adj),
                all_keys_unique=len(brep.alignment())
                == len(brep.face_keys)
                + len(brep.edge_keys)
                + len(brep.loose_edge_keys),
                variants=results,
            ),
            indent=2,
        )
    )
    c.close()


if __name__ == "__main__":
    main()
