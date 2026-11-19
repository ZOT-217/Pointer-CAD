"""Read unchanged Unified payload bytes from flat files or a staged local tar.

Adapted from the existing deployment/local_compiled.py storage adapter. No
codec transformation or candidate rewriting occurs here.
"""

import gzip, json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _locations(path):
    return json.loads(Path(path).read_text())


def read_compiled(path):
    path = Path(path)
    root = path.parents[2] if path.parent.name == "records" else None
    mapping = root / "compiled-locations.json" if root else None
    if mapping is None or not mapping.is_file():
        with gzip.open(path, "rt") as f:
            return json.load(f)
    ref = _locations(str(mapping))[str(path.relative_to(root))]
    archive = Path(ref["archive"])
    if not archive.is_relative_to(root):
        raise ValueError("compiled archive escapes local supervision root")
    with archive.open("rb") as f:
        f.seek(ref["offset"])
        compressed = f.read(ref["size"])
    if len(compressed) != ref["size"]:
        raise EOFError(str(path))
    return json.loads(gzip.decompress(compressed))
