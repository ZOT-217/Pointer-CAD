"""Small canonical-record reader. Supports direct AOSS files and tar byte ranges.

No corpus extraction, geometry execution, or supervision compilation is performed.
"""

import io
import os
import json
import pathlib
import shutil
import zipfile
from functools import lru_cache
from cad_mllm_workspace_paths import local_path


@lru_cache(maxsize=1)
def _local_map(path):
    with open(path) as stream:
        return json.load(stream)


def iter_records(index_path):
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if not record["complete_history"]:
                    raise ValueError("Expected a complete record")
                yield record


class AssetReader(io.RawIOBase):
    def __init__(self, locator):
        source = locator.get("path") or locator["archive"]
        effective = locator
        mirror = os.environ.get("CAD_MLLM_AOSS_MIRROR")
        if mirror and source.startswith("/mnt/aoss/"):
            relative = pathlib.Path(source).relative_to("/mnt/aoss")
            if ".." in relative.parts:
                raise ValueError("asset locator escapes AOSS root")
            mapping_path = os.environ.get("CAD_MLLM_LOCAL_ASSET_MAP")
            mapped = None
            if mapping_path:
                mapping = _local_map(mapping_path)
                if "archive" in locator:
                    mapped = (
                        mapping["ranges"]
                        .get(str(relative), {})
                        .get(f"{locator['offset']}:{locator['size']}")
                    )
                else:
                    mapped = mapping["files"].get(str(relative))
            if mapped:
                effective = mapped
                path = mapped.get("path") or mapped["archive"]
            else:
                path = pathlib.Path(mirror) / relative
                if "archive" in locator:
                    member = (
                        pathlib.Path(mirror)
                        / ".ranges"
                        / relative
                        / f"{locator['offset']}-{locator['size']}.bin"
                    )
                    if member.is_file():
                        path = member
                        effective = {"offset": 0, "size": locator["size"]}
            # Never fall back to AOSS if a local training root was requested.
        else:
            path = source
        self.file = open(local_path(path), "rb")
        self.base = effective.get("offset", 0)
        self.length = effective.get("size")
        if self.length is None:
            self.file.seek(0, 2)
            self.length = self.file.tell()
        self.position = 0
        self.file.seek(self.base)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.length + offset
        )
        if target < 0:
            raise ValueError("negative seek")
        self.position = target
        self.file.seek(self.base + target)
        return target

    def read(self, n=-1):
        n = (
            max(0, self.length - self.position)
            if n < 0
            else min(n, max(0, self.length - self.position))
        )
        data = self.file.read(n)
        self.position += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def close(self):
        if hasattr(self, "file"):
            self.file.close()
        super().close()


def read_bytes(locator):
    with AssetReader(locator) as f:
        return f.read()


def read_json(locator):
    return json.loads(read_bytes(locator))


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
