"""Prepared upstream CRS sample → PCAD admission → Native → supervision.

Source pruning is owned by CAD-MLLM-Pipeline. This entry point accepts only
prepared upstream records and does not silently prune raw corpus inputs.
"""

import time
from collections import Counter
from pathlib import Path
from cad_mllm_assets import read_json
from cadquery2crs.dataset import FORMAT as SAMPLE_FORMAT
from cadquery2crs.crs.validation import document_v07_from_dict
from cadquery2crs.crs.reconstruction import reconstruct_v07_document
from .admission import require_active_results
from .normalization import global_transform
from .runtime import State
from .production_native import dump, write_snapshot, execution_bindings
from .supervision import compile_supervision


def compile_record(row, destination):
    if row.get("format") != SAMPLE_FORMAT or row.get("status") != "prepared":
        raise ValueError(
            "prepared_crs_sample_required:run_cadquery2crs.dataset.cli_first"
        )
    if not row.get("validation", {}).get("success"):
        raise ValueError("prepared_crs_reconstruction_required")
    started = time.monotonic()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    progress = dict(pruned_json=False, native=False, supervision=False, stage="input")
    status_path = destination / "stages.json"

    def stage(name, **values):
        progress.update(values, stage=name, seconds=time.monotonic() - started)
        dump(status_path, progress)

    stage("input")
    source = read_json(row["assets"]["crs"])
    pruning = row["pruning"]
    document = document_v07_from_dict(source)
    dump(destination / "pruned-crs.json", source)
    dump(
        destination / "provenance.json",
        dict(
            record_key=row["record_key"],
            source_crs=row["assets"]["crs"],
            pruning=pruning,
        ),
    )
    stage("admission", pruned_json=True)
    require_active_results(source)
    stage(
        "native",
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
        source_operation_histogram=row["source_operation_histogram"],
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
