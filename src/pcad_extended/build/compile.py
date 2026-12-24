"""Prepared upstream CRS sample → PCAD admission and precheck → Native → supervision.

Source pruning is owned by CAD-MLLM-Pipeline. This entry point accepts only
prepared upstream records and does not silently prune raw corpus inputs.
"""

import time
from collections import Counter
from pathlib import Path
from cad_mllm_assets import read_json
from cadquery2crs.cq_assets.storage import sha256_file
from cadquery2crs.dataset import FORMAT as SAMPLE_FORMAT
from cadquery2crs.crs.validation import document_v07_from_dict
from pcad_extended import CONTRACT
from pcad_extended.build.admission import require_active_results
from pcad_extended.conditioning.assets import conditioning_coverage
from pcad_extended.build.prefixes import replay_source_prefixes
from pcad_extended.build.snapshots import dump
from pcad_extended.build.supervision import check_numeric_ranges, compile_supervision
from pcad_extended.representation.normalization import normalize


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
        "numeric_precheck",
        result_bodies=len(source["result_bodies"]),
        removed_actions=pruning["removed_actions"],
    )
    normalized, normalization = normalize(source)
    check_numeric_ranges(normalized, normalization)
    stage("native")
    bindings, binding_errors, native_stats = replay_source_prefixes(
        document, source, destination
    )
    stage("supervision", native=True, **native_stats)
    dump(
        destination / "execution-bindings.json",
        dict(selections=bindings, errors=binding_errors),
    )
    if binding_errors:
        raise ValueError("binding:" + binding_errors[0]["reason"])
    actions, terminal = compile_supervision(
        row,
        source,
        pruning,
        bindings,
        destination / "native",
        destination,
        normalized=normalized,
        normalization=normalization,
    )
    stage("complete", supervision=True)
    lengths = [len(a["value_ids"]) for a in [*actions, terminal]]
    return dict(
        record_key=row["record_key"],
        source=row["source"],
        split=row["split"],
        identity=row["identity"],
        contract=CONTRACT,
        normalization_version=normalization["version"],
        supervision_sha256=sha256_file(destination / "supervision.json"),
        **({"variant_id": row["variant_id"]} if "variant_id" in row else {}),
        conditioning_coverage=conditioning_coverage(row["assets"]),
        actions=len(actions),
        operation_histogram=dict(Counter(e["type"] for e in source["sequence"])),
        source_operation_histogram=row["source_operation_histogram"],
        pruned_actions=pruning["removed_actions"],
        status="retained",
        tokens=sum(lengths),
        action_lengths=lengths,
        max_candidate_bank=native_stats["max_candidate_bank"],
        native_seconds=native_stats["native_seconds"],
        native_blocks_transformed=0,
        native_terminal_sampled=sum(
            1
            for o in source["features"][source["sequence"][-1]["feature"]].get(
                "body_outputs", []
            )
        ),
        native_blocks_sampled=native_stats["native_blocks"],
        result_bodies=len(source["result_bodies"]),
        stages=progress,
        seconds=time.monotonic() - started,
    )
