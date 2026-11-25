"""Committed CAD state and the five typed Pointer banks."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from cadquery2crs.crs.contexts import ReconstructionContext
from cadquery2crs.runtime import CandidateRegistry, ProfileState, SketchReferenceState
from cadquery2crs.representation.ir import RefKind
from pcad_extended.execution.datum_frame import identity_transform
from pcad_extended.representation.grammar import BANK_KINDS


def plain(value):
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def key_dict(candidate):
    k = candidate.key
    return dict(kind=k.kind.value, owner=k.owner, local_index=k.local_index)


@dataclass
class State:
    context: ReconstructionContext = field(default_factory=ReconstructionContext)
    active_bodies: tuple = ()
    body_graph: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    sequence: tuple = ()
    global_transform: dict = field(default_factory=identity_transform)

    def __post_init__(self):
        self.registry = CandidateRegistry(self, self.context.bodies)

    @property
    def step_index(self):
        return len(self.sequence)

    @property
    def historical_bodies(self):
        return tuple(k for k in self.context.bodies if k not in self.active_bodies)

    @property
    def profiles(self):
        return {k: ProfileState(k, p, t) for k, (p, t) in self.context.profiles.items()}

    @property
    def sketch_references(self):
        return {
            k: SketchReferenceState(k, None, r)
            for k, r in self.context.references.items()
        }

    def candidates(self, kind, **kwargs):
        return self.registry.candidates(kind, **kwargs)

    def bank(self, slot, field=()):
        if slot not in BANK_KINDS:
            raise ValueError("unknown_pointer_type:" + slot)
        candidates = list(self.candidates(RefKind(slot), include_historical=True))
        return tuple(candidates)

    def bind(self, slot, key, field=()):
        matches = [c for c in self.bank(slot, field) if key_dict(c) == key]
        if len(matches) != 1:
            raise ValueError(
                "pointer_absent_from_committed_bank:" + slot + ":" + str(key)
            )
        return matches[0]


def candidate_snapshot(state):
    """Exactly five typed banks from the committed CAD prefix."""
    banks = {slot: [key_dict(c) for c in state.bank(slot)] for slot in BANK_KINDS}
    return banks, []
