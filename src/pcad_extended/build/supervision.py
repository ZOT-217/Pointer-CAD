"""Encode and validate PCAD actions against committed source-prefix snapshots.

This does not continuously execute the quantized token history.
"""

import json
from pathlib import Path
from cadquery2crs.crs.contexts import ValidationContext
from pcad_extended import VERSION, CONTRACT
from pcad_extended.build.snapshots import dump
from pcad_extended.candidates.native import FrozenState
from pcad_extended.execution.lowering import Lowerer
from cadquery2crs.crs.features import REGISTRY as HANDLERS
from pcad_extended.execution.datum_frame import validate_feature
from pcad_extended.representation.encoder import Encoder, key
from pcad_extended.representation.grammar import (
    FIELD_KINDS,
    N,
    emit,
    encode,
    parse,
    tokens_from_ids,
)


class _NumericPrecheckEncoder(Encoder):
    def body_candidate(self, path, kind):
        # A temporary typed key preserves the pointer branch (e.g. pface).
        # It is unique per use and never written or used for supervision.
        bank = "FACE" if kind == "PLANE" else FIELD_KINDS.get(kind, (kind,))[0]
        return key(bank, path)


def check_numeric_ranges(normalized, normalization):
    """Check numeric slots without resolving candidates or building supervision."""
    encoder = _NumericPrecheckEncoder(normalized, normalization, {})
    for entry in normalized["sequence"]:
        try:
            tree = encoder.action(entry["feature"])
            emit(N("Action"), tree, [], {})
        except ValueError as exc:
            if str(exc).startswith(("out_of_range:", "nonfinite:")):
                raise
            # Leave other representation errors to the ordinary compile path.


def _validate_action_on_source_state(
    payload, state, original, fid, validation, global_transform
):
    """Decode and check one action against its saved source state."""
    state.context.selections = validation.selections
    selected = {e["position"]: e["key"] for e in payload["pointer_targets"]}
    tree, _ = parse(tokens_from_ids(payload["value_ids"]), selected, bind=state.bind)
    lower = Lowerer(state)
    feature = lower.action(tree)
    validation.selections.update(lower.selections)
    validation.references = dict(state.reference_data)
    recorded = {
        **feature,
        **{
            k: original[k]
            for k in ("name", "body_outputs", "bounding_box")
            if k in original
        },
    }
    handler = HANDLERS[feature["type"]]
    handler.validate_structure(recorded, "$.action")
    validate_feature(handler, recorded, "$.action", validation, global_transform)
    validation.seen_features.add(fid)
    if feature["type"] == "Sketch":
        from cadquery2crs.crs.geometry.profiles import (
            validate_profiles,
            profile_wires,
        )

        validate_profiles(feature["profiles"], "$.profiles")
        for profile in feature["profiles"].values():
            profile_wires(profile, feature["transform"])
        validation.sketches[fid] = set(feature["profiles"])
        validation.profiles.update(
            {pid: (fid, p) for pid, p in feature["profiles"].items()}
        )
    validation.bodies.update({o["body"]: fid for o in original.get("body_outputs", [])})


def compile_supervision(
    row, source, pruning, bindings, native, destination, *, normalized, normalization
):
    """Compile one admitted record against its saved source states."""
    native = Path(native)
    destination = Path(destination)
    dump(destination / "normalization.json", normalization)
    encoder = Encoder(normalized, normalization, dict(selections=bindings))
    actions = []
    validation = ValidationContext()
    for step, entry in enumerate(source["sequence"]):
        fid = entry["feature"]
        payload, _ = encode(encoder.action(fid))
        raw = json.loads((native / f"candidates-{step:06d}.json").read_text())
        state = FrozenState(raw, source, normalization)
        _validate_action_on_source_state(
            payload,
            state,
            normalized["features"][fid],
            fid,
            validation,
            normalization["global"],
        )
        actions.append(
            {
                **payload,
                "action_index": step,
                "operation": entry["type"],
                "snapshot": f"native/state-{step:06d}.json",
            }
        )
    terminal, _ = encode(encoder.terminal(), terminal=True)
    step = len(actions)
    terminal.update(
        action_index=step, operation="End", snapshot=f"native/state-{step:06d}.json"
    )
    dump(
        destination / "supervision.json",
        dict(
            format=VERSION,
            contract=CONTRACT,
            record_key=row["record_key"],
            source=row["source"],
            split=row["split"],
            identity=row["identity"],
            normalization=normalization,
            **({"variant_id": row["variant_id"]} if "variant_id" in row else {}),
            pruning=pruning,
            crs="pruned-crs.json",
            actions=actions,
            end=terminal,
            assets={
                k: v
                for k, v in row["assets"].items()
                if k in ("rgb", "pointcloud_surface")
            },
        ),
    )
    return actions, terminal
