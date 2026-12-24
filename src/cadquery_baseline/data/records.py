"""Read complete CQ records and resolve optional geometry locators."""

from __future__ import annotations

import json
import os
from functools import lru_cache

MODALITIES = ("mesh", "pointcloud_surface", "pointcloud_interior")
SCHEMA = "cad-geometry-locator-supplement-v1"


def record_key(record):
    return (record["source"], record["record_key"], record["variant_id"])


def iter_records(index_path):
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if not record["complete_history"]:
                    raise ValueError("Expected a complete record")
                yield record


@lru_cache(maxsize=2)
def read_supplement(path):
    entries = {}
    with open(path) as stream:
        for line in stream:
            entry = json.loads(line)
            if entry.get("schema") != SCHEMA or entry["record_key"] in entries:
                raise ValueError("unsupported or duplicate geometry locator supplement")
            if set(entry["assets"]) - set(MODALITIES):
                raise ValueError("supplement may only add mesh/pointcloud assets")
            entries[entry["record_key"]] = entry
    return entries


def supplement_record(record, path=None):
    """Explicit path or opt-in environment. Existing locators always win.

    Supports canonical `assets` and r3 compiled `asset_references` records.
    No global monkeypatch or upstream metadata mutation. Returns the original
    object when no supplement is selected or this record has no entry.
    """
    path = path or os.environ.get("CAD_MLLM_GEOMETRY_LOCATORS")
    if not path:
        return record
    entry = read_supplement(str(path)).get(record["record_key"])
    if entry is None:
        return record
    if list(record.get("identity", ())) != entry["identity"]:
        raise ValueError("geometry locator supplement identity mismatch")
    field = "asset_references" if "asset_references" in record else "assets"
    assets = record[field]
    # Bind even slim compiled records to the source release's Native record.
    if assets.get("native_v2", {}).get("record.pack") != entry["native_record_pack"]:
        raise ValueError("geometry locator supplement Native/source binding mismatch")
    merged = {**entry["assets"], **assets}
    return {**record, field: merged, "geometry_locator_supplement": SCHEMA}
