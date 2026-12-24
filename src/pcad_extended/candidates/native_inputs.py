"""Record-local CPU input cache; never retains trainable Native activations."""

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

# The seventh face channel can contain extreme finite curvature at singularities.
FACE_CURVATURE_LIMIT = 1e8


@dataclass(frozen=True)
class OwnerInputs:
    metadata: dict
    faces: torch.Tensor
    edges: torch.Tensor
    loose: torch.Tensor
    src: tuple
    dst: tuple


@dataclass(frozen=True)
class NativeInputs:
    # Strong references keep an in-flight action valid after LRU/record eviction.
    owners: tuple
    declared_names: tuple
    declared_curves: torch.Tensor | None


class NativeInputCache:
    """256 MiB retained raw inputs per rank, using the old B+ LRU approach.

    Values are CPU tensors/metadata, treated as immutable by the encoder. The
    limit covers retained payloads, not Python overhead or inputs held by an
    active action. Oversized blocks are loaded normally, never dropped. This
    plain Python object has no parameters/buffers and is absent from checkpoints.
    """

    def __init__(self, max_bytes=256 << 20):
        if max_bytes < 0:
            raise ValueError("negative_native_cache_budget")
        self.max_bytes = max_bytes
        self.root = None
        self.entries = OrderedDict()
        self.retained_bytes = 0

    def _get(self, key, loader):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]
        value, size = loader()
        if size <= self.max_bytes:
            while self.entries and self.retained_bytes + size > self.max_bytes:
                _, (_, removed) = self.entries.popitem(last=False)
                self.retained_bytes -= removed
            self.entries[key] = value, size
            self.retained_bytes += size
        return value

    def prepare(self, root, snapshot):
        root = Path(root).absolute()
        if root != self.root:
            self.entries.clear()
            self.retained_bytes = 0
            self.root = root

        def load_owner(block):
            text = (root / f"{block}.json").read_text()
            meta = json.loads(text)
            with np.load(root / f"{block}.npz", allow_pickle=False) as data:
                arrays = tuple(
                    torch.from_numpy(np.asarray(data[name], dtype=np.float32))
                    for name in (
                        "face_features",
                        "edge_features",
                        "loose_edge_features",
                    )
                )
            faces, edges, loose = arrays
            faces[..., 6].clamp_(-FACE_CURVATURE_LIMIT, FACE_CURVATURE_LIMIT)
            pairs = meta["face_adjacency"]
            src = tuple(p[0] for p in pairs) + tuple(p[1] for p in pairs)
            dst = tuple(p[1] for p in pairs) + tuple(p[0] for p in pairs)
            size = (
                len(text.encode())
                + sum(a.numel() * a.element_size() for a in arrays)
                + 8 * (len(src) + len(dst))
            )
            return OwnerInputs(meta, faces, edges, loose, src, dst), size

        owners = tuple(
            self._get(
                ("owner", owner["block"]),
                lambda block=owner["block"]: load_owner(block),
            )
            for owner in snapshot["owners"]
        )
        names, curves = (), None
        if snapshot["profiles"] or snapshot["references"]:
            step = snapshot["step_index"]

            def load_declared():
                with np.load(
                    root / f"declared-{step:06d}.npz", allow_pickle=False
                ) as data:
                    names = tuple(data.files)
                    curves = (
                        torch.from_numpy(
                            np.asarray(
                                np.stack([data[n] for n in names]), dtype=np.float32
                            )
                        )
                        if names
                        else None
                    )
                size = sum(len(n.encode()) for n in names) + (
                    curves.numel() * curves.element_size() if curves is not None else 0
                )
                return (names, curves), size

            names, curves = self._get(("declared", step), load_declared)
        return NativeInputs(owners, names, curves)


def key_string(key):
    return (key["kind"], key["owner"], key["local_index"])
