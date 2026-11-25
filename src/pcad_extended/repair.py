"""Strict-contract metadata overlay; never execute CAD or resample Native."""

import json
from copy import deepcopy
from pathlib import Path

from . import CONTRACT
from .encoder import Encoder
from .grammar import (
    BANK_KINDS,
    bank_name,
    encode,
    parse,
    pointer_selections,
    tokens_from_ids,
)
from .normalization import normalize


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def strict_snapshot(snapshot):
    result = {
        **snapshot,
        "candidate_banks": {k: snapshot["candidate_banks"][k] for k in BANK_KINDS},
        "parameter_candidates": [],
    }
    for kind, bank in result["candidate_banks"].items():
        if any(key["kind"] != kind for key in bank):
            raise ValueError("mixed_typed_bank:" + kind)
    return result


def repair_record(source, destination, conditioning=None):
    source = Path(source).resolve()
    if source.is_file():
        source = source.parent
    destination = Path(destination)
    old = json.loads((source / "supervision.json").read_text())
    record = deepcopy(old)
    if conditioning is not None:
        from .inputs import matched_record

        record = matched_record(record, conditioning)
    document = json.loads((source / record["crs"]).read_text())
    affected = []
    for payload in record["actions"]:
        if payload["operation"] != "Sketch":
            continue
        key = payload["pointer_values"][1]
        if isinstance(key, dict) and key["kind"] in ("WORLD_DATUM", "SKETCH_REFERENCE"):
            affected.append(payload["action_index"])
    if affected:
        normalized, normalization = normalize(document)
        if normalization != record["normalization"]:
            raise ValueError("normalization_changed")
        bindings = json.loads((source / "execution-bindings.json").read_text())
        encoder = Encoder(normalized, normalization, bindings)
        for index in affected:
            payload = record["actions"][index]
            encoded, _ = encode(encoder.action(document["sequence"][index]["feature"]))
            record["actions"][index] = {**payload, **encoded}
    snapshots = {}
    for payload in [*record["actions"], record["end"]]:
        snapshot = strict_snapshot(
            json.loads((source / payload["snapshot"]).read_text())
        )
        selected = pointer_selections(payload["value_ids"], payload["pointer_values"])
        _, events = parse(
            tokens_from_ids(payload["value_ids"]),
            selected,
            terminal=payload["operation"] == "End",
        )
        if events != payload["pointer_targets"]:
            raise ValueError("pointer_metadata_mismatch")
        for event in events:
            bank = snapshot["candidate_banks"][bank_name(event["slot"], event["field"])]
            if any(key not in bank for key in event["positive_keys"]):
                raise ValueError("target_not_in_committed_bank")
        snapshots[payload["snapshot"]] = snapshot
    # No partial artifact is created until the whole record passes metadata checks.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "native").mkdir()
    for path in (source / "native").iterdir():
        if path.is_file() and not path.name.startswith("state-"):
            (destination / "native" / path.name).symlink_to(path)
    for relative, snapshot in snapshots.items():
        dump(destination / relative, snapshot)
    for name in (
        record["crs"],
        "normalization.json",
        "execution-bindings.json",
        "provenance.json",
    ):
        if (source / name).exists():
            (destination / name).symlink_to(source / name)
    record["contract"] = CONTRACT
    dump(destination / "supervision.json", record)
    receipt = {
        "source_record_root": str(source),
        "contract": CONTRACT,
        "reencoded_sketches": affected,
        "unchanged_actions": [
            p["action_index"]
            for p in old["actions"]
            if p["action_index"] not in affected
        ],
        "normalization_unchanged": record["normalization"] == old["normalization"],
        "native_geometry": "symlinks to existing arrays; no reconstruction",
        "action_lengths": [
            len(p["value_ids"]) for p in [*record["actions"], record["end"]]
        ],
    }
    dump(destination / "strict-repair.json", receipt)
    return receipt
