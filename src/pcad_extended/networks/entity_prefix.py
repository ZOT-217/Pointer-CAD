"""Prefix embeddings in causal order: completed actions, live objects, progress."""

import torch
from torch import nn
from pcad_extended.conditioning.history import ROLES, SUMMARY_SIZE
from pcad_extended.representation.grammar import BANK_KINDS


class EntityPrefix(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.summary = nn.Sequential(
            nn.Linear(SUMMARY_SIZE, 128), nn.GELU(), nn.Linear(128, hidden)
        )
        self.role = nn.Embedding(len(ROLES) + 1, hidden)
        self.kind = nn.Embedding(len(BANK_KINDS), hidden)
        nn.init.normal_(self.kind.weight, std=0.02)
        nn.init.normal_(self.role.weight, std=0.02)

    def forward(self, snapshot, geometry, model):
        history = snapshot["committed"]
        current = snapshot["current_keys"]
        weight = model.context_projection.weight

        def ids(x):
            return torch.tensor(x, device=weight.device, dtype=torch.long)

        parts = []
        order = []
        objects = []
        if history:
            op = model.value_embedding(ids([h.operation for h in history]))
            params = weight.new_tensor([h.attributes for h in history])
            parts.append(op + self.summary(params))
            for i, h in enumerate(history):
                order.append(i)
                for role, key in h.objects:
                    order.append(len(history) + len(objects))
                    objects.append((role, key))
        for key in current:
            order.append(len(history) + len(objects))
            objects.append((len(ROLES), key))
        if objects:
            roles, keys = zip(*objects)
            vectors = torch.stack([geometry[k] for k in keys]).to(weight.dtype)
            parts.append(
                model.context_projection(vectors)
                + self.role(ids(roles))
                + self.kind(ids([BANK_KINDS.index(k[0]) for k in keys]))
            )
        counts = [len(history)] + [
            sum(k[0] == kind for k in current) for kind in BANK_KINDS
        ]
        parts.append(model.progress_projection(weight.new_tensor([counts]).log1p()))
        order.append(len(order))
        return torch.cat(parts).index_select(0, ids(order))[None]
