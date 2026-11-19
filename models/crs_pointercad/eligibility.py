"""Diagnostic operation-local masks; immutable full banks retain their indices.

CRS Fillet/Chamfer select one body version. Historical owners remain legal.
The active-only mode is an explicitly unsafe counterfactual, never a default. The owner restriction uses a decoded/teacher PREFIX, never future GT.
Kept out of production defaults until accuracy/coverage and freegen are measured.
"""

import torch


def operation_local_mask(bank, role, state, selection_state=None, *, mode="off"):
    if mode not in {"off", "active_counterfactual", "owner"}:
        raise ValueError("eligibility mode must be off/active_counterfactual/owner")
    valid = torch.ones(len(bank), dtype=torch.bool)
    # The existing role allowlist only labels plain Fillet/Chamfer EDGE lists
    # as unordered. Paired components and other reference fields stay intact.
    if mode == "off" or not role.unordered or role.kind != "EDGE":
        return valid
    selected = (
        selection_state.selected_keys.get(role.scope, set())
        if selection_state
        else set()
    )
    owners = {getattr(k, "owner", None) for k in selected}
    owners.discard(None)
    if mode == "owner" and len(owners) > 1:
        raise ValueError("Fillet/Chamfer prefix crosses body versions")
    for i, e in enumerate(bank):
        owner = getattr(e.external_key, "owner", e.legal_metadata.get("owner"))
        body = state.body_version_registry.get(owner)
        if body is None:
            raise ValueError("eligible EDGE lacks pre-action owner record")
        valid[i] = (
            body.active
            if mode == "active_counterfactual"
            else not owners or owner in owners
        )
    return valid
