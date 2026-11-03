"""Causal selection semantics for the v1 compact operation token stream.

This observer never chooses or masks Label/Value tokens. It sees the same
already consumed labels in teacher forcing and free generation. Only known
distinct-entity fields are constrained; ordered/single references are untouched.
"""
from collections import defaultdict

import torch

from .selection import SelectionRole, SelectionState
from .brep_bridge import FrozenCandidateKey

SELECTION_CONTRACT = "unified-pointer-list-v1"
ACTION_TOKENS = {"<ss>", "<se>", "<sr>", "<sw>", "<sloft>", "<sm>",
                 "<sh>", "<sf>", "<sc>", "<sbool>", "<st>", "<ssplit>"}


class TopologyUnavailable(ValueError):
    """Prefix Native evidence cannot certify incidence; never widen the bank."""


def receipt_resolver(receipt, state):
    """Bind an offline exact-incidence receipt to its certified prefix only."""
    if (receipt.get('format') != 'unified-pointer-exact-incidence-v1'
            or receipt['action_index'] != state.action_index
            or receipt['execution_id'] != state.certified_execution_id):
        raise ValueError('topology receipt does not match the certified prefix')
    rows = {}
    for entry in receipt['entries']:
        key = FrozenCandidateKey.from_dict(entry['edge'])
        if key in rows: raise ValueError('duplicate topology receipt EDGE')
        rows[key] = frozenset(FrozenCandidateKey.from_dict(k) for k in entry['faces'])
    return lambda key: rows.get(key, frozenset())


class TokenSelection:
    def __init__(self, action_id, prepared_brep=None, topology_resolver=None):
        self.action_id = action_id
        self.topology = SelectionState.with_topology(prepared_brep).topology or {}
        self.topology_resolver = topology_resolver
        self.history = SelectionState()  # No implicit owner filtering.
        self.operation = None
        self.phase = None
        self.epoch = 0
        self.counts = defaultdict(int)
        self.pending_edge = None

    def role(self, label):
        kind = label.removeprefix("PTR_")
        field = None
        paired = False
        if self.phase == "edges" and kind == "EDGE":
            field = "edges" if self.operation == "<sf>" else "input_entities.edges"
        elif self.phase == "pairs" and kind in {"EDGE", "FACE"}:
            paired = True
            field = "input_entities.edge_sides"
            if (kind == "EDGE") != (self.pending_edge is None):
                raise ValueError("TwoDistances requires alternating EDGE then FACE")
        elif self.phase in {"target_bodies", "tool_bodies"} and kind == "BODY":
            field = self.phase
        if field is None:
            return SelectionRole(self.action_id, "single", "single", kind)
        unit = self.counts[field]
        component = ("edge" if kind == "EDGE" else "distance_one_face") if paired else field
        # Epoch prevents a malformed repeated action opener from reusing a scope.
        return SelectionRole(self.action_id, f"{self.epoch}:{field}", component, kind,
                             "paired" if paired else "set", kind != "FACE", unit, component)

    def valid_mask(self, bank, role, *, device=None):
        valid = self.history.valid_mask(bank, role, device=device)
        if role.semantics == "paired" and role.kind == "FACE":
            edge = self.pending_edge
            adjacent = self.topology.get(edge)
            if not adjacent and self.topology_resolver is not None:
                # Resolve only the already selected EDGE against committed state.
                # The callback receives neither the teacher FACE nor future keys.
                adjacent = frozenset(self.topology_resolver(edge))
                if any(k.kind != "FACE" or k.owner != edge.owner for k in adjacent):
                    raise ValueError("resolved adjacency has wrong kind or owner")
                self.topology[edge] = adjacent
            if not adjacent:
                raise TopologyUnavailable(f"no certified FACE adjacency for {edge}; no fallback")
            if len(adjacent) != 2:
                raise ValueError(f"TwoDistances requires a manifold EDGE with two distinct FACEs: {edge}")
            valid &= torch.tensor([entry.external_key in adjacent for entry in bank],
                                  dtype=torch.bool, device=device)
            if int(valid.sum()) != len(adjacent):
                raise TopologyUnavailable(f"adjacent FACE keys absent from bank for {edge}")
        return valid

    def mask_scores(self, scores, bank, role):
        valid = self.valid_mask(bank, role, device=scores.device)
        if not bool(valid.any()):
            raise ValueError("selection list exhausted; model must predict its own list terminator")
        return scores.masked_fill(~valid, -torch.inf)

    def observe_pointer(self, label, bank, index):
        role = self.role(label)
        key = bank.index_to_external(index)
        if str(getattr(key.kind, "value", key.kind)) != role.kind:
            raise ValueError("pointer CandidateKey kind mismatch")
        if not bool(self.valid_mask(bank, role)[index]):
            raise ValueError(f"illegal prefix selection in {role.list_id}: {key}")
        self.history.observe(bank, role, index, enforce=True)
        if role.semantics == "paired":
            if role.kind == "EDGE":
                self.pending_edge = key
            else:
                self.pending_edge = None
                self.counts["input_entities.edge_sides"] += 1
        elif role.unique:
            self.counts[role.role] += 1
        else:
            self._close_list()
        return role

    def _close_list(self):
        if self.pending_edge is not None:
            raise ValueError("TwoDistances list ended before the selected EDGE's FACE")
        self.phase = None
        self.history = SelectionState()

    def observe_label(self, label):
        if label.startswith("PTR_"):
            raise ValueError("pointer labels require an observed CandidateKey")
        if label in ACTION_TOKENS:
            self._close_list()
            self.epoch += 1
            self.counts.clear()
            self.operation = label
            self.phase = {"<sf>": "edges", "<sc>": "variant",
                          "<sbool>": "boolean_operation"}.get(label)
        elif self.phase == "variant":
            self.phase = {"EqualDistanceChamferType": "edges",
                          "TwoDistancesChamferType": "pairs"}.get(label)
        elif self.phase == "boolean_operation":
            if label in {"UNION", "CUT", "INTERSECT"}:
                self.phase = "target_bodies"
            elif label != "<bo>":
                self._close_list()
        elif label == "<list_sep>" and self.phase == "target_bodies":
            self._close_list()
            self.phase = "tool_bodies"
        elif self.phase in {"edges", "pairs", "target_bodies", "tool_bodies"}:
            self._close_list()
        if label in {"<es>", "<em>"}:
            self._close_list()
            self.operation = None
