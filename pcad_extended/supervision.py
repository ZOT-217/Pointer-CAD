"""Encode and validate PCAD actions against committed source-prefix snapshots.

This does not continuously execute the quantized token history.
"""

import json
from pathlib import Path
from cadquery2crs.crs.contexts import ValidationContext
from . import VERSION, CONTRACT
from .admission import require_active_results
from .production_native import dump
from .normalization import normalize
from .native import FrozenState
from .runtime import Lowerer, HANDLERS
from .datum_frame import validate_feature
from .encoder import Encoder
from .grammar import encode, parse, tokens_from_ids


def compile_supervision(row, source, pruning, bindings, native, destination):
    """Compile against saved committed states; no replay or Native sampling."""
    native = Path(native)
    destination = Path(destination)
    require_active_results(source)
    normalized, normalization = normalize(source)
    dump(destination / "normalization.json", normalization)
    encoder = Encoder(normalized, normalization, dict(selections=bindings))
    actions = []
    validation = ValidationContext()
    committed_selections = {}
    for step, entry in enumerate(source["sequence"]):
        payload, _ = encode(encoder.action(entry["feature"]))
        raw = json.loads((native / f"candidates-{step:06d}.json").read_text())
        state = FrozenState(raw, source, normalization)
        state.context.selections = committed_selections
        selected = {e["position"]: e["key"] for e in payload["pointer_targets"]}
        tree, _ = parse(
            tokens_from_ids(payload["value_ids"]), selected, bind=state.bind
        )
        lower = Lowerer(state)
        feature = lower.action(tree)
        committed_selections.update(lower.selections)
        validation.selections = committed_selections
        validation.references = dict(state.reference_data)
        original = normalized["features"][entry["feature"]]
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
        validate_feature(
            handler, recorded, "$.action", validation, normalization["global"]
        )
        fid = entry["feature"]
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
        validation.bodies.update(
            {o["body"]: fid for o in original.get("body_outputs", [])}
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
