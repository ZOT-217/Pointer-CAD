"""Pre-action owner Body context for EDGE scoring keys."""

from __future__ import annotations

from torch import nn

from .candidates import CandidateBank
from .contracts import CandidateEntry, PointerType


def _owner_id(key):
    owner = getattr(key, "owner", None)
    return (
        getattr(owner, "value", owner)
        if owner is not None
        else getattr(key, "value", None)
    )


def _edge_owner_id(entry):
    key_owner = getattr(entry.external_key, "owner", None)
    key_owner = getattr(key_owner, "value", key_owner)
    metadata_owner = entry.legal_metadata.get("owner")
    metadata_owner = getattr(metadata_owner, "value", metadata_owner)
    if (
        key_owner is not None
        and metadata_owner is not None
        and key_owner != metadata_owner
    ):
        raise ValueError(
            "EDGE CandidateKey owner disagrees with pre-action candidate metadata"
        )
    return key_owner if key_owner is not None else metadata_owner


class EdgeOwnerContext(nn.Module):
    """Add the existing owner BODY representation to each EDGE scoring key."""

    def __init__(self, pointer_dim: int = 128):
        super().__init__()
        if pointer_dim != 128:
            raise ValueError("EDGE owner context requires the 128-D candidate contract")
        self.projection = nn.Linear(pointer_dim, pointer_dim, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(
        self, state, edge_bank: CandidateBank, body_bank: CandidateBank
    ) -> CandidateBank:
        if (
            edge_bank.pointer_type is not PointerType.EDGE
            or body_bank.pointer_type is not PointerType.BODY
        ):
            raise ValueError("owner context requires EDGE and BODY candidate banks")
        if not len(edge_bank):
            return edge_bank

        body_embeddings = {}
        for entry in body_bank:
            owner = _owner_id(entry.external_key)
            if owner is None or owner in body_embeddings or entry.embedding is None:
                raise ValueError(
                    "BODY candidate lookup has an invalid or repeated owner embedding"
                )
            body_embeddings[owner] = entry.embedding

        snapshot_owners = None
        if state.certified_snapshot is not None:
            snapshot_owners = {
                _owner_id(row.key)
                for row in state.certified_snapshot.candidates(
                    "BODY", include_historical=True
                )
            }

        entries = []
        for entry in edge_bank:
            owner_id = _edge_owner_id(entry)
            owner = (
                state.body_version_registry.get(owner_id)
                if owner_id is not None
                else None
            )
            if owner is None or owner.creation_action_index >= state.action_index:
                raise ValueError(
                    "EDGE owner is absent or future-dated in the pre-action Body registry"
                )
            if snapshot_owners is not None and owner_id not in snapshot_owners:
                raise ValueError(
                    "certified EDGE owner is absent from pre-action BODY rows"
                )
            if owner_id not in body_embeddings:
                raise ValueError(
                    "valid EDGE owner is missing from the encoded BODY candidate lookup"
                )
            historical = entry.legal_metadata.get("historical")
            if historical is not None and bool(historical) == bool(owner.active):
                raise ValueError(
                    "EDGE historical metadata disagrees with its pre-action Body record"
                )
            original = entry.embedding
            if original is None:
                raise ValueError("EDGE candidate lacks its Native embedding")
            context = body_embeddings[owner_id].to(
                device=original.device, dtype=self.projection.weight.dtype
            )
            key = original + self.projection(context).to(original.dtype)
            metadata = dict(entry.legal_metadata)
            metadata["edge_owner_base_embedding"] = original
            entries.append(
                CandidateEntry(entry.external_key, entry.semantic, key, metadata)
            )
        return CandidateBank.build(PointerType.EDGE, entries)
