"""Historical Mixed500K helpers; locator IO is shared with Pipeline."""

import json
import pathlib
import shutil
import zipfile
from cad_mllm_assets import (
    AssetReader,
    read_bytes as read_bytes,
    read_json as read_json,
)


def iter_records(index_path):
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if not record["complete_history"]:
                    raise ValueError("Expected a complete record")
                yield record


def open_native(record):
    """Return the original Native V2 ZIP, seekable inside its published tar shard."""
    return zipfile.ZipFile(AssetReader(record["assets"]["native_v2"]["record.pack"]))


def materialize_record(record, destination):
    """Copy one record's compiler inputs for consumers requiring ordinary paths."""
    dest = pathlib.Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    items = {
        "crs.json": record["assets"]["crs"],
        "source.py": record["assets"]["cadquery"],
        "action_supervision.json": record["assets"]["action_supervision"],
        "pointer_v06.json": record["assets"]["existing_bplus"],
    }
    items.update(
        {"native/" + name: ref for name, ref in record["assets"]["native_v2"].items()}
    )
    items.update(
        {
            f"images/view_{ref['view_index']:02d}.png": ref
            for ref in record["assets"]["rgb"]
        }
    )
    for name, ref in items.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with AssetReader(ref) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
    (dest / "canonical_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )
    return dest
