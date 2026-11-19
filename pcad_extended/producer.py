"""Frozen CRS → pruned CRS → exact replay Native → v1.1 supervision.

No canonical Native/STEP is needed. Sampling and all source validation use the
existing CRS runtime. Failed later stages leave earlier derived products intact.
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from cadquery2crs.crs.validation import document_v07_from_dict
from cadquery2crs.crs.reconstruction import reconstruct_v07_document
from cadquery2crs.crs.contexts import ValidationContext
from cadquery2crs.crs.geometry.selection import (
    resolve_selection_use,
    resolve_workplane_face_use,
    resolve_edge_batch_assignment,
)
from cadquery2crs.representation.ir import RefKind
from scripts.mixed500k_asset_reader import read_json
from . import VERSION, CONTRACT
from .pruning import prune
from .normalization import normalize, global_transform
from .native import sample_owner, declared_arrays, FrozenState
from .runtime import State, Lowerer, HANDLERS, plain, key_dict, candidate_snapshot
from .datum_frame import validate_feature
from .encoder import Encoder
from .grammar import encode, parse, tokens_from_ids, BANK_KINDS


def dump(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def selection_uses(value, path):
    if isinstance(value, dict):
        if "selection" in value and "source" in value:
            yield path, value
        else:
            for k, v in value.items():
                yield from selection_uses(v, path + "." + k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from selection_uses(v, f"{path}[{i}]")


def execution_bindings(feature, fid, state):
    """Resolve current use sites against the reconstructed prefix, never old IDs."""
    uses = list(selection_uses(feature, "$.features." + fid))
    rows = []
    grouped = defaultdict(list)
    for path, use in uses:
        if use["source"]["type"] != "Body":
            continue
        owner = use["source"]["body"]
        geometry = state.context.selections[use["selection"]]["geometry"]
        kind = (
            RefKind.FACE
            if geometry["type"].endswith("Surface") or path.endswith(".reference_plane")
            else RefKind.EDGE
        )
        grouped[(owner, kind)].append((path, use))
    for (owner, kind), entries in grouped.items():
        candidates = state.candidates(kind, body=owner, include_historical=True)
        if kind == RefKind.EDGE and feature["type"] in (
            "FilletFeature",
            "ChamferFeature",
        ):
            entities = resolve_edge_batch_assignment(
                [use for _, use in entries], state.context, state.context.bodies[owner]
            )
        else:
            entities = [
                resolve_workplane_face_use(use, state.context)
                if path.endswith(".reference_plane")
                else resolve_selection_use(
                    use,
                    state.context,
                    expected="face" if kind == RefKind.FACE else "edge",
                    shell_marker=feature["type"] == "ShellFeature",
                )
                for path, use in entries
            ]
        for (path, use), entity in zip(entries, entities):
            matches = [
                c
                for c in candidates
                if c.kernel_entity is entity or c.kernel_entity.isSame(entity)
            ]
            if len(matches) != 1:
                raise ValueError("binding:nonunique_execution_candidate:" + path)
            rows.append(
                dict(
                    json_path=path,
                    selection=use["selection"],
                    execution_candidate=key_dict(matches[0]),
                )
            )
    return rows


def raw_snapshot(state):
    return dict(
        step_index=state.step_index,
        active_bodies=list(state.active_bodies),
        candidates={
            kind: [
                dict(
                    key=key_dict(c),
                    geometry=plain(c.geometry),
                    metadata=plain(c.metadata),
                )
                for c in state.candidates(RefKind(kind), include_historical=True)
            ]
            for kind in BANK_KINDS
        },
    )


def write_snapshot(state, source, normalization, native, blocks):
    """Sample each actual owner once unless its executed topology changes."""
    raw = raw_snapshot(state)
    owners = []
    sampled = 0
    for body, shape in state.context.bodies.items():
        identity = [
            r
            for kind in ("FACE", "EDGE")
            for r in raw["candidates"][kind]
            if r["key"]["owner"] == body
        ]
        # Historical status changes do not change sampling or local CandidateKeys.
        identity = [
            dict(
                key=r["key"],
                geometry=r["geometry"],
                locator=r["metadata"].get("locator"),
            )
            for r in identity
        ]
        previous = blocks.get(body)
        if previous is None or previous["identity"] != identity:
            block = f"body-{body}-at-{state.step_index:06d}"
            info = sample_owner(shape, body, normalization["global"], native / block)
            info["production"] = "reconstructed_pruned_crs"
            dump(native / f"{block}.json", info)
            blocks[body] = dict(identity=identity, block=block)
            sampled += 1
        owners.append(dict(owner=body, block=blocks[body]["block"]))
    frozen = FrozenState(raw, source, normalization)
    banks, parameters = candidate_snapshot(frozen)
    arrays, declared = declared_arrays(frozen.profile_data, frozen.reference_data)
    np.savez_compressed(native / f"declared-{state.step_index:06d}.npz", **arrays)
    snapshot = dict(
        step_index=state.step_index,
        global_transform=normalization["global"],
        owners=owners,
        active_bodies=list(state.active_bodies),
        candidate_banks=banks,
        parameter_candidates=parameters,
        **declared,
    )
    dump(native / f"state-{state.step_index:06d}.json", snapshot)
    # Exact reconstructed candidates support subsequent compilation/validation.
    dump(native / f"candidates-{state.step_index:06d}.json", raw)
    return sampled, max(map(len, banks.values()))


def compile_supervision(row, source, pruning, bindings, native, destination):
    """Compile against saved committed states; no replay or Native sampling."""
    native = Path(native)
    destination = Path(destination)
    roots = [r["body"] for r in source["result_bodies"]]
    if set(pruning["final_live_bodies"]) != set(roots):
        raise ValueError(
            "pruning:final_live_body_mismatch:"
            + ",".join(sorted(set(pruning["final_live_bodies"]) ^ set(roots)))
        )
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


def compile_record(row, destination):
    started = time.monotonic()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    progress = dict(pruned_json=False, native=False, supervision=False, stage="pruning")
    status_path = destination / "stages.json"

    def stage(name, **values):
        progress.update(values, stage=name, seconds=time.monotonic() - started)
        dump(status_path, progress)

    stage("pruning")
    source, pruning = prune(read_json(row["assets"]["crs"]), require_live_results=False)
    document = document_v07_from_dict(source)  # Full existing CRS v0.7 validation.
    dump(destination / "pruned-crs.json", source)
    dump(
        destination / "provenance.json",
        dict(
            record_key=row["record_key"],
            source_crs=row["assets"]["crs"],
            pruning=pruning,
        ),
    )
    stage(
        "native",
        pruned_json=True,
        result_bodies=len(source["result_bodies"]),
        removed_actions=pruning["removed_actions"],
    )
    normalization = {"global": global_transform(source)}
    dump(destination / "normalization.json", normalization)
    native = destination / "native"
    native.mkdir()
    blocks = {}
    bindings = []
    binding_errors = []
    sampled = 0
    max_bank = 0
    native_started = time.monotonic()

    def capture(step, entry, context, active, graph):
        nonlocal sampled, max_bank
        state = State(
            context=context,
            active_bodies=active,
            body_graph=graph,
            sequence=tuple(source["sequence"][:step]),
        )
        count, size = write_snapshot(state, source, normalization, native, blocks)
        sampled += count
        max_bank = max(max_bank, size)
        if step < len(source["sequence"]):
            fid = source["sequence"][step]["feature"]
            try:
                bindings.extend(execution_bindings(source["features"][fid], fid, state))
            except Exception as exc:
                binding_errors.append(
                    dict(step=step, reason=f"{type(exc).__name__}:{exc}")
                )

    result = reconstruct_v07_document(document, validate=False, _on_step=capture)
    if not result.success:
        dump(
            destination / "reconstruction.json",
            dict(
                success=False,
                failure_kind=result.failure_kind,
                feature=result.feature_id,
                error=result.error,
                checkpoints=result.checkpoints,
            ),
        )
        raise ValueError(
            f"reconstruction:{result.failure_kind}:{result.feature_id}:{result.error}"
        )
    roots = [r["body"] for r in source["result_bodies"]]
    if any(b not in result.bodies for b in roots):
        raise ValueError("reconstruction:missing_result_root")
    dump(
        destination / "reconstruction.json",
        dict(
            success=True,
            result_bodies=roots,
            checkpoints=result.checkpoints,
            owner_mapping="CRS executor output declarations",
            final_geometry="declared result roots",
            native_blocks=sampled,
        ),
    )
    native_seconds = time.monotonic() - native_started
    stage(
        "supervision",
        native=True,
        native_seconds=native_seconds,
        native_blocks=sampled,
        max_candidate_bank=max_bank,
    )
    # Free inference has no target-root oracle. Preserve source/Native products,
    # but never train an EOS target that requires hidden result selection.
    if set(pruning["final_live_bodies"]) != set(roots):
        raise ValueError(
            "pruning:final_live_body_mismatch:"
            + ",".join(sorted(set(pruning["final_live_bodies"]) ^ set(roots)))
        )
    dump(
        destination / "execution-bindings.json",
        dict(selections=bindings, errors=binding_errors),
    )
    if binding_errors:
        raise ValueError("binding:" + binding_errors[0]["reason"])
    actions, terminal = compile_supervision(
        row, source, pruning, bindings, native, destination
    )
    stage("complete", supervision=True)
    lengths = [len(a["value_ids"]) for a in [*actions, terminal]]
    return dict(
        record_key=row["record_key"],
        source=row["source"],
        split=row["split"],
        actions=len(actions),
        operation_histogram=dict(Counter(e["type"] for e in source["sequence"])),
        source_operation_histogram=row["operation_histogram"],
        pruned_actions=pruning["removed_actions"],
        status="retained",
        tokens=sum(lengths),
        action_lengths=lengths,
        max_candidate_bank=max_bank,
        native_seconds=native_seconds,
        native_blocks_transformed=0,
        native_terminal_sampled=sum(
            1
            for o in source["features"][source["sequence"][-1]["feature"]].get(
                "body_outputs", []
            )
        ),
        native_blocks_sampled=sampled,
        result_bodies=len(roots),
        stages=progress,
        seconds=time.monotonic() - started,
    )
