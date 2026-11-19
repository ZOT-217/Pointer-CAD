"""Operation/role-local pointer state. No token offsets or target lengths in decoding.

Role inference is deliberately an allowlist. New compiler versions can attach an
explicit SelectionRole to each logical slot, independently of position remapping.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping
import re

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SelectionRole:
    action_id: int | str
    list_id: str
    role: str
    kind: str
    semantics: str = "single"
    unique: bool = False
    unit_id: int | str | None = None
    subposition: str | int | None = None

    @property
    def scope(self):
        return self.action_id, self.list_id, self.role, self.kind

    @property
    def unordered(self):
        return self.semantics == "set" and self.unique


def selection_role(
    operation: str, field_path: str, kind: str, action_id=0
) -> SelectionRole:
    """Shared by certified source maps and live grammar roles (no GT needed)."""
    operation = str(operation).lower().replace("feature", "")
    operation = {"<sf>": "fillet", "<sc>": "chamfer", "<sbool>": "boolean"}.get(
        operation, operation
    )
    kind = str(getattr(kind, "value", kind)).removeprefix("PTR_")
    pair = re.fullmatch(
        r"(?:input_entities\.)?edge_sides\[(\d+)\]\.(edge|distance_one_face)",
        field_path,
    )
    if operation == "chamfer" and pair:
        # The pair is an ordered logical unit. Schema does not establish a
        # unique FACE constraint; neither component is independently shuffled.
        # The executor rejects duplicate seed EDGE references. The incident
        # FACE may legally repeat across distinct EDGE/FACE units.
        unique = kind == "EDGE" and pair[2] == "edge"
        return SelectionRole(
            action_id,
            "input_entities.edge_sides",
            pair[2],
            kind,
            "paired",
            unique,
            int(pair[1]),
            pair[2],
        )
    match = re.fullmatch(r"(.+)\[(\d+)\]", field_path)
    root = match[1] if match else field_path
    unit = int(match[2]) if match else None
    if (
        kind == "EDGE"
        and operation in {"fillet", "chamfer"}
        and root in {"edges", "input_entities.edges"}
    ):
        return SelectionRole(action_id, root, "edges", kind, "set", True, unit)
    if (
        kind == "BODY"
        and operation == "boolean"
        and root in {"target_bodies", "tool_bodies"}
    ):
        # Keep the schema's order; uniqueness is local to each role.
        return SelectionRole(action_id, root, root, kind, "ordered", True, unit)
    return SelectionRole(
        action_id, root, root, kind, "ordered" if match else "single", False, unit
    )


def role_from_spec(spec: Mapping[str, Any]) -> SelectionRole:
    role = spec.get("selection_role")
    if isinstance(role, SelectionRole):
        return role
    if isinstance(role, Mapping):
        return SelectionRole(**role)
    # Old callers keep P0 semantics unless they supply semantic metadata.
    return SelectionRole(0, "", "", str(spec.get("pointer_type", "")))


@dataclass
class SelectionState:
    """One action/request owns this object. Keys are authoritative, rows diagnostic.

    Rebuild masks by key so storage permutation cannot change entity identity.
    No GT set is stored here: training observes GT prefix, decoding predictions.
    """

    selected_keys: dict[tuple, set[Any]] = field(
        default_factory=lambda: defaultdict(set)
    )
    selected_rows: dict[tuple, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )

    topology: dict | None = None
    pair_edges: dict = field(default_factory=dict)

    @classmethod
    def with_topology(cls, breps, enabled=True):
        if not enabled or breps is None:
            return cls()
        if not isinstance(breps, (tuple, list)):
            breps = [breps]
        topology = {}
        for brep in breps:
            if brep is None:
                continue
            for key, adjacent in zip(brep.edge_keys, brep.face_adjacency):
                faces = frozenset(brep.face_keys[int(i)] for i in adjacent)
                if key in topology and topology[key] != faces:
                    raise ValueError("conflicting CandidateKey topology")
                topology[key] = faces
            # Empty incidence is explicit unknown, not a proof of no incident faces.
            for key in brep.loose_edge_keys:
                topology.setdefault(key, frozenset())
        return cls(topology=topology)

    def valid_mask(self, bank, role: SelectionRole, *, device=None, enabled=True):
        selected = (
            self.selected_keys.get(role.scope, set())
            if enabled and role.unique
            else set()
        )
        valid = torch.tensor(
            [entry.external_key not in selected for entry in bank],
            dtype=torch.bool,
            device=device,
        )
        if (
            self.topology is not None
            and (role.semantics == "paired" or role.unordered)
            and role.kind == "EDGE"
        ):
            # CRS Fillet/Chamfer reconstruct all seeds on the first EDGE's
            # body. Scope to that decoded prefix owner; historical owners are
            # still available for the first selection. Never inspect future GT.
            owners = {key.owner for key in self.selected_keys.get(role.scope, set())}
            if len(owners) > 1:
                raise ValueError("Fillet/Chamfer EDGE list crosses body versions")
            if owners:
                valid &= torch.tensor(
                    [entry.external_key.owner in owners for entry in bank],
                    dtype=torch.bool,
                    device=device,
                )
        if (
            self.topology is not None
            and role.semantics == "paired"
            and role.kind == "FACE"
            and role.role == "distance_one_face"
        ):
            edge = self.pair_edges.get((role.action_id, role.list_id, role.unit_id))
            if edge is None:
                raise ValueError(
                    "paired FACE must follow its EDGE in the same logical unit"
                )
            incident = self.topology.get(edge)
            if incident:
                valid &= torch.tensor(
                    [entry.external_key in incident for entry in bank],
                    dtype=torch.bool,
                    device=device,
                )
            else:
                # Unknown loose-EDGE incidence: same-owner FACE fallback. Never
                # widen a known incident set or use the teacher FACE as a hint.
                valid &= torch.tensor(
                    [
                        getattr(entry.external_key, "owner", None) == edge.owner
                        for entry in bank
                    ],
                    dtype=torch.bool,
                    device=device,
                )
            if not bool(valid.any()):
                raise ValueError(
                    "paired EDGE has no eligible FACE in the certified bank"
                )
        return valid

    def mask_scores(self, scores, bank, role, *, enabled=True):
        valid = self.valid_mask(bank, role, device=scores.device, enabled=enabled)
        if not bool(valid.any()):
            raise ValueError("selection list exhausted its candidate bank")
        return scores.masked_fill(~valid, -torch.inf), valid

    def observe(self, bank, role, index, *, enforce=False):
        key = bank.index_to_external(int(index))
        if enforce and role.unique and key in self.selected_keys[role.scope]:
            raise ValueError("duplicate CandidateKey in unique selection list")
        if role.semantics == "paired" and role.kind == "EDGE":
            self.pair_edges[(role.action_id, role.list_id, role.unit_id)] = key
        self.selected_keys[role.scope].add(key)
        self.selected_rows[role.scope].append(int(index))


def teacher_order(specs, *, randomize=False, generator=None):
    """Move target payloads only among singleton units of a plain unordered set.

    Positions, source IDs and role/subposition stay bound to their use sites.
    Paired and ordered units are never flattened or shuffled.
    """
    result = [dict(s) if isinstance(s, Mapping) else s for s in specs]
    if not randomize:
        return result
    groups = defaultdict(list)
    for i, spec in enumerate(result):
        if isinstance(spec, Mapping) and role_from_spec(spec).unordered:
            groups[role_from_spec(spec).scope].append(i)
    for indices in groups.values():
        unit_ids = [role_from_spec(result[i]).unit_id for i in indices]
        if len(set(unit_ids)) != len(unit_ids):
            # An expanded semantic unit may own multiple flat markers. Keep
            # its existing order until the compiler supplies unit boundaries.
            continue
        targets = [
            {
                k: result[i][k]
                for k in ("target_index", "target_key", "teacher_candidate_key")
                if k in result[i]
            }
            for i in indices
        ]
        order = torch.randperm(len(indices), generator=generator).tolist()
        for i, j in zip(indices, order):
            for k in ("target_index", "target_key", "teacher_candidate_key"):
                result[i].pop(k, None)
            result[i].update(targets[j])
    return result


def teacher_masks(
    specs, banks, *, no_repeat=False, remaining_set=False, breps=None, topology=False
):
    """Online supervision: labels may see full GT; causal masks see prefix only."""
    if len(specs) != len(banks):
        raise ValueError("pointer specs and banks must align")
    targets, groups = [], defaultdict(set)
    for spec, bank in zip(specs, banks):
        role = role_from_spec(spec)
        key = spec.get("teacher_candidate_key", spec.get("target_key"))
        if key is None:
            key = bank.index_to_external(int(spec["target_index"]))
        targets.append(key)
        if role.unordered and remaining_set:
            if key in groups[role.scope]:
                raise ValueError(
                    "GT unique selection list contains duplicate CandidateKey"
                )
            groups[role.scope].add(key)
    state = SelectionState.with_topology(breps, topology)
    valid_masks, positives, multi = [], [], []
    for spec, bank, key in zip(specs, banks, targets):
        role = role_from_spec(spec)
        is_multi = remaining_set and role.unordered
        # A+ excludes selected positives from BCE even in P2 (unmasked decoder).
        valid = state.valid_mask(bank, role, enabled=no_repeat or is_multi)
        if spec.get("topology_valid_mask") is not None:
            valid &= spec["topology_valid_mask"].to(valid.device)
        keys = (
            groups[role.scope] - state.selected_keys.get(role.scope, set())
            if is_multi
            else {key}
        )
        positive = bank.positive_mask(keys)
        if int(positive.sum()) != len(keys) or bool((positive & ~valid).any()):
            raise ValueError(
                "remaining GT targets must be present and legal in the current bank"
            )
        valid_masks.append(valid)
        positives.append(positive)
        multi.append(is_multi)
        state.observe(bank, role, bank.external_to_index(key), enforce=no_repeat)
    return tuple(valid_masks), tuple(positives), tuple(multi)


def remaining_set_loss(logits, positives, valid_masks, multi_slots, *, objective="bce"):
    """Balanced BCE or log remaining-positive probability mass.

    BCE gives each nonempty class weight 1/2 (one-class slots use weight 1).
    Softmax uses logsumexp(valid) - logsumexp(remaining positives).
    Non-set slots retain categorical CE.
    Masked -inf rows are sliced out BEFORE BCE, avoiding inf*0 and NaN gradients.
    """
    if objective not in {"bce", "softmax"}:
        raise ValueError("remaining-set objective must be bce or softmax")
    if not len(logits) == len(positives) == len(valid_masks) == len(multi_slots):
        raise ValueError("loss slots must align")
    losses = []
    for scores, positive, valid, multi in zip(
        logits, positives, valid_masks, multi_slots
    ):
        valid = valid.to(scores.device)
        positive = positive.to(scores.device)
        if (
            positive.shape != scores.shape
            or valid.shape != scores.shape
            or bool((positive & ~valid).any())
        ):
            raise ValueError("invalid pointer supervision masks")
        y, x = positive[valid], scores[valid].float()
        if not bool(y.any()) or not bool(torch.isfinite(x).all()):
            raise ValueError("pointer loss requires finite legal logits and a positive")
        if multi and objective == "softmax":
            # Marginal likelihood of choosing ANY remaining positive. FP32
            # logsumexp avoids exp overflow even for very large full banks.
            losses.append(torch.logsumexp(x, 0) - torch.logsumexp(x[y], 0))
        elif multi:
            terms = [F.softplus(-x[y]).mean()]
            if bool((~y).any()):
                terms.append(F.softplus(x[~y]).mean())
            losses.append(torch.stack(terms).mean())
        else:
            if int(y.sum()) != 1:
                raise ValueError("ordered/single slot requires one positive")
            losses.append(F.cross_entropy(x[None], y.nonzero().flatten()))
    return (
        (torch.stack(losses).mean(), len(losses))
        if losses
        else (torch.zeros((), requires_grad=True), 0)
    )


def configure_pointer(model, mode="P0", *, random_order=False, objective="bce"):
    if objective not in {"bce", "softmax"}:
        raise ValueError("remaining-set objective must be bce or softmax")
    model.pointer_set_objective = objective
    if mode not in {"P0", "P1", "P2", "P3"}:
        raise ValueError("pointer mode must be P0/P1/P2/P3")
    model.pointer_no_repeat = mode in {"P1", "P3"}
    model.pointer_remaining_set = mode in {"P2", "P3"}
    model.pointer_random_order = bool(random_order)
    return model
