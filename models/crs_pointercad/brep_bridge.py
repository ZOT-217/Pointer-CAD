"""Prepared native Pointer-CAD BRep inputs and explicit candidate alignment."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Optional
import time
from typing import Any, Mapping
from zipfile import ZipFile

import numpy as np


@dataclass(frozen=True)
class FrozenCandidateKey:
    kind: str
    owner: str | None
    local_index: int

    @classmethod
    def from_dict(cls, item: Mapping[str, Any]) -> "FrozenCandidateKey":
        return cls(str(item["kind"]), item.get("owner"), int(item["local_index"]))


class PreparedSnapshot:
    """Pure-data stand-in for causal candidate enumeration in GPU training."""

    def __init__(self, metadata: Mapping[str, Any]):
        self.step_index = int(metadata["step_index"])
        self.active_bodies = tuple(metadata["active_bodies"])
        self.historical_bodies = tuple(metadata["historical_bodies"])
        self.body_graph = SimpleNamespace(
            nodes=tuple(SimpleNamespace(**item) for item in metadata["body_nodes"])
        )
        self._bodies = {
            item["body_id"]: item["geometry"] for item in metadata["body_nodes"]
        }
        self.profiles = {
            key: SimpleNamespace(**value)
            for key, value in metadata.get("profiles", {}).items()
        }
        self.sketch_references = {
            key: SimpleNamespace(**value)
            for key, value in metadata.get("sketch_references", {}).items()
        }
        self.references = dict(metadata.get("references", {}))
        self._candidates = {}
        for kind, rows in metadata["candidates"].items():
            self._candidates[kind] = tuple(
                SimpleNamespace(
                    key=FrozenCandidateKey.from_dict(item["key"]),
                    owner=item["key"].get("owner"),
                    geometry=item.get("geometry"),
                    metadata=item.get("metadata", {}),
                )
                for item in rows
            )

    def candidates(self, kind, *, body=None, include_historical=False):
        label = str(getattr(kind, "value", kind))
        rows = self._candidates.get(label, ())
        if body is not None:
            rows = tuple(item for item in rows if item.owner == body)
        if not include_historical:
            rows = tuple(item for item in rows if not item.metadata.get("historical"))
        return rows


@dataclass(frozen=True)
class PreparedBRep:
    """Deterministic UV-Net inputs for one causal prefix snapshot.

    ``face_keys`` and ``edge_keys`` are semantic CRS keys in graph row order;
    they are never inferred from an array index during candidate resolution.
    """

    graph: Any
    face_features: np.ndarray
    edge_features: np.ndarray
    face_keys: tuple[Any, ...]
    edge_keys: tuple[Any, ...]
    face_adjacency: tuple[tuple[int, int], ...]
    loose_edge_features: np.ndarray | None = None
    loose_edge_keys: tuple[Any, ...] = ()

    def alignment(self) -> dict[Any, tuple[str, int]]:
        result = {}
        for index, key in enumerate(self.face_keys):
            if key in result:
                raise ValueError("duplicate FACE CandidateKey in prepared BRep")
            result[key] = ("FACE", index)
        for index, key in enumerate(self.edge_keys):
            if key in result:
                raise ValueError("duplicate EDGE CandidateKey in prepared BRep")
            result[key] = ("EDGE", index)
        for index, key in enumerate(self.loose_edge_keys):
            if key in result:
                raise ValueError("duplicate loose EDGE CandidateKey in prepared BRep")
            result[key] = ("LOOSE_EDGE", index)
        return result

    def metadata(self) -> dict[str, Any]:
        return {
            "face_count": len(self.face_keys),
            "edge_count": len(self.edge_keys),
            "face_keys": [_key_dict(key) for key in self.face_keys],
            "edge_keys": [_key_dict(key) for key in self.edge_keys],
            "loose_edge_keys": [_key_dict(key) for key in self.loose_edge_keys],
            "face_adjacency": [list(pair) for pair in self.face_adjacency],
            "face_shape": list(self.face_features.shape),
            "edge_shape": list(self.edge_features.shape),
            "loose_edge_shape": list(self.loose_edge_features.shape)
            if self.loose_edge_features is not None
            else [0, 32, 12],
        }

    def to_dgl(self):
        """Create the official graph input without changing semantic keys."""
        try:
            import dgl
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "DGL and torch are required for native graph materialization"
            ) from exc
        src = [pair[0] for pair in self.face_adjacency]
        dst = [pair[1] for pair in self.face_adjacency]
        graph = dgl.graph((src, dst), num_nodes=len(self.face_keys))
        graph.ndata["x"] = torch.from_numpy(self.face_features)
        graph.edata["x"] = torch.from_numpy(self.edge_features)
        return dgl.add_reverse_edges(graph, copy_ndata=True, copy_edata=True)


def _key_dict(key: Any) -> dict[str, Any]:
    kind = getattr(getattr(key, "kind", None), "value", getattr(key, "kind", None))
    return {
        "kind": kind,
        "owner": getattr(key, "owner", None),
        "local_index": getattr(key, "local_index", None),
    }


def validate_candidate_alignment(
    prepared: PreparedBRep, *, candidate_keys: Mapping[Any, Any] | None = None
) -> dict[str, Any]:
    """Check one-to-one semantic key alignment before encoder execution."""
    alignment = prepared.alignment()
    if candidate_keys is not None:
        missing = [key for key in candidate_keys if key not in alignment]
        if missing:
            raise ValueError(
                f"candidate keys are absent from prepared native BRep: {missing[:3]!r}"
            )
    if prepared.face_features.shape[0] != len(prepared.face_keys):
        raise ValueError("FACE tensor rows do not match FACE candidate keys")
    if prepared.edge_features.shape[0] != len(prepared.edge_keys):
        raise ValueError("EDGE tensor rows do not match EDGE candidate keys")
    if prepared.loose_edge_features is not None and prepared.loose_edge_features.shape[
        0
    ] != len(prepared.loose_edge_keys):
        raise ValueError("loose EDGE tensor rows do not match EDGE candidate keys")
    return {
        "status": "PASS",
        "face_rows": len(prepared.face_keys),
        "edge_rows": len(prepared.edge_keys),
        "loose_edge_rows": len(prepared.loose_edge_keys),
        "one_to_one": True,
    }


def save_prepared_brep(prepared: PreparedBRep, root: str | Path) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "face_features.npy", prepared.face_features)
    np.save(root / "edge_features.npy", prepared.edge_features)
    if prepared.loose_edge_features is not None:
        np.save(root / "loose_edge_features.npy", prepared.loose_edge_features)
    (root / "metadata.json").write_text(
        json.dumps(prepared.metadata(), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def load_prepared_brep(
    root: str | Path, *, graph: Any = None, key_loader=None
) -> PreparedBRep:
    root = Path(root)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if key_loader is None:
        key_loader = FrozenCandidateKey.from_dict
    face_keys = tuple(key_loader(item) for item in metadata["face_keys"])
    edge_keys = tuple(key_loader(item) for item in metadata["edge_keys"])
    prepared = PreparedBRep(
        graph,
        np.load(root / "face_features.npy", allow_pickle=False),
        np.load(root / "edge_features.npy", allow_pickle=False),
        face_keys,
        edge_keys,
        tuple(tuple(pair) for pair in metadata["face_adjacency"]),
        np.load(root / "loose_edge_features.npy", allow_pickle=False)
        if (root / "loose_edge_features.npy").exists()
        else None,
        tuple(key_loader(item) for item in metadata.get("loose_edge_keys", ())),
    )
    validate_candidate_alignment(prepared)
    if graph is None:
        object.__setattr__(prepared, "graph", prepared.to_dgl())
    return prepared


def load_prepared_state(root: str | Path):
    """Load a causal step without importing CadQuery/OCC."""
    from .contracts import ExecutionState

    root = Path(root)
    metadata = json.loads((root / "state.json").read_text(encoding="utf-8"))
    snapshot = PreparedSnapshot(metadata)
    state = ExecutionState.from_runtime_snapshot(snapshot)
    brep = load_prepared_brep(root)
    return state, brep


class PackedV2Record:
    """One verified record pack; decoded owner arrays have a fixed byte budget."""

    def __init__(
        self,
        path: str | Path,
        expected_sha256: str,
        *,
        cache_bytes: int = 128 << 20,
        max_member_bytes: int = 64 << 20,
        max_state_bytes: Optional[int] = None,
        verified_stat=None,
    ):
        self.path = Path(path)
        self.cache_bytes = cache_bytes
        self.max_member_bytes = max_member_bytes
        if max_state_bytes is None:
            configured = os.environ.get("B4_NATIVE_MAX_STATE_BYTES")
            max_state_bytes = int(configured) if configured else 256 << 20
        if not 256 << 20 <= max_state_bytes <= 512 << 20:
            raise ValueError(
                "native V2 state decode budget must be between 256 and 512 MiB"
            )
        self.max_state_bytes = max_state_bytes
        started = time.perf_counter()
        self.stat_identity = self.fingerprint(self.path)
        if verified_stat is None:
            digest = hashlib.sha256()
            with self.path.open("rb") as source:
                for chunk in iter(lambda: source.read(8 << 20), b""):
                    digest.update(chunk)
            if (
                digest.hexdigest() != expected_sha256
                or self.fingerprint(self.path) != self.stat_identity
            ):
                raise ValueError("native V2 pack changed since provisional admission")
        elif verified_stat != self.stat_identity:
            raise ValueError("native V2 verified receipt is stale")
        self.hash_seconds = time.perf_counter() - started
        self.hash_bytes = self.path.stat().st_size if verified_stat is None else 0
        self.archive = ZipFile(self.path)
        self.owners: OrderedDict[str, tuple[dict, tuple[np.ndarray, ...]]] = (
            OrderedDict()
        )
        self.owner_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.decoded_bytes = 0

    @staticmethod
    def fingerprint(path):
        stat = Path(path).stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def _json(self, name):
        if self.archive.getinfo(name).file_size > self.max_member_bytes:
            raise MemoryError("native V2 JSON exceeds decode bound")
        return json.loads(self.archive.read(name))

    def close(self):
        self.archive.close()
        self.owners.clear()
        self.owner_bytes = 0

    def _owner(self, block: str):
        if block in self.owners:
            self.hits += 1
            self.owners.move_to_end(block)
            return self.owners[block]
        self.misses += 1
        if len(block) != 8 or not block.isdecimal():
            raise ValueError("invalid native V2 owner block")
        json_name, npz_name = f"payloads/{block}.json", f"payloads/{block}.npz"
        for name in (json_name, npz_name):
            info = self.archive.getinfo(name)
            if (
                info.file_size > self.max_member_bytes
                or info.compress_size > self.max_member_bytes
            ):
                raise MemoryError(
                    f"native V2 member exceeds {self.max_member_bytes} byte decode bound: {name}"
                )
        meta = self._json(json_name)
        npz_bytes = self.archive.read(npz_name)
        with ZipFile(io.BytesIO(npz_bytes)) as nested:
            expanded = sum(info.file_size for info in nested.infolist())
            if expanded > self.cache_bytes or any(
                info.file_size > self.max_member_bytes for info in nested.infolist()
            ):
                raise MemoryError("native V2 owner arrays exceed decode bound")
            for info in nested.infolist():
                with nested.open(info) as stream:
                    version = np.lib.format.read_magic(stream)
                    shape, _, dtype = np.lib.format._read_array_header(stream, version)
                    if (
                        dtype.hasobject
                        or dtype != np.float32
                        or np.prod(shape, dtype=object) * dtype.itemsize
                        > self.max_member_bytes
                    ):
                        raise MemoryError(
                            "native V2 NPZ header exceeds array decode bound"
                        )
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as payload:
            arrays = tuple(
                payload[name]
                for name in ("face_features", "edge_features", "loose_edge_features")
            )
        size = sum(array.nbytes for array in arrays)
        self.decoded_bytes += size
        if size > self.cache_bytes:
            raise MemoryError(
                f"owner block exceeds {self.cache_bytes} byte cache bound"
            )
        while self.owners and self.owner_bytes + size > self.cache_bytes:
            _, (_, evicted) = self.owners.popitem(last=False)
            self.owner_bytes -= sum(array.nbytes for array in evicted)
            self.evictions += 1
        self.owners[block] = (meta, arrays)
        self.owner_bytes += size
        return meta, arrays

    def state_for(self, action_index: int, *, certified_execution_id=None):
        from .contracts import ExecutionState

        prefix = f"step-{action_index:06d}/"
        if self.fingerprint(self.path) != self.stat_identity:
            raise ValueError("native V2 pack changed while cached")
        state_data = self._json(prefix + "state.json")
        view = self._json(prefix + "view.json")
        if (
            state_data["step_index"] != action_index
            or view.get("format") != "stage2a3-native-view-v2"
        ):
            raise ValueError("native V2 causal step mismatch")
        owners = state_data["active_bodies"] + state_data["historical_bodies"]
        if [row["owner"] for row in view["owners"]] != owners:
            raise ValueError("native V2 owner order mismatch")
        estimated = 0
        for owner_view in view["owners"]:
            block = owner_view["block"]
            info = self.archive.getinfo(f"payloads/{block}.npz")
            if info.file_size > self.max_member_bytes:
                raise MemoryError("native V2 owner member exceeds decode bound")
            meta = (
                self.owners[block][0]
                if block in self.owners
                else self._json(f"payloads/{block}.json")
            )
            estimated += sum(
                len(keys) * np.prod(shape) * 4
                for keys, shape in zip(meta["keys"], ((32, 32, 8), (32, 12), (32, 12)))
            )
        if estimated > self.max_state_bytes:
            raise MemoryError("native V2 state exceeds decode budget")
        rows = [[], [], []]
        keys = [[], [], []]
        pairs = []
        for owner_view in view["owners"]:
            meta, arrays = self._owner(owner_view["block"])
            if meta["owner"] != owner_view["owner"]:
                raise ValueError("native V2 owner mismatch")
            offset = len(keys[0])
            for index, shape in enumerate(((32, 32, 8), (32, 12), (32, 12))):
                value = arrays[index]
                item_keys = meta["keys"][index]
                if (
                    value.dtype != np.float32
                    or value.shape[1:] != shape
                    or len(value) != len(item_keys)
                ):
                    raise ValueError("native V2 owner feature/key shape mismatch")
                if any(key["owner"] != meta["owner"] for key in item_keys):
                    raise ValueError("native V2 owner CandidateKey mismatch")
                rows[index].append(value)
                keys[index].extend(
                    FrozenCandidateKey.from_dict(key) for key in item_keys
                )
            for pair in meta["face_adjacency"]:
                if len(pair) != 2 or any(
                    not isinstance(i, int) or not 0 <= i < len(meta["keys"][0])
                    for i in pair
                ):
                    raise ValueError("native V2 adjacency endpoint mismatch")
                pairs.append((offset + pair[0], offset + pair[1]))
        features = [
            np.concatenate(group) if group else np.zeros((0, *shape), np.float32)
            for group, shape in zip(rows, ((32, 32, 8), (32, 12), (32, 12)))
        ]
        brep = PreparedBRep(
            None,
            features[0],
            features[1],
            tuple(keys[0]),
            tuple(keys[1]),
            tuple(pairs),
            features[2],
            tuple(keys[2]),
        )
        validate_candidate_alignment(brep)
        if len(pairs) != len(brep.edge_keys):
            raise ValueError("native V2 EDGE adjacency mismatch")
        for kind, prepared_keys in (
            ("FACE", brep.face_keys),
            ("EDGE", brep.edge_keys + brep.loose_edge_keys),
        ):
            state_keys = tuple(
                FrozenCandidateKey.from_dict(item["key"])
                for item in state_data["candidates"][kind]
            )
            if len(set(state_keys)) != len(state_keys) or set(state_keys) != set(
                prepared_keys
            ):
                raise ValueError(f"native V2 {kind} candidate mismatch")
        snapshot = PreparedSnapshot(state_data)
        state = ExecutionState.from_runtime_snapshot(snapshot)
        if certified_execution_id is not None:
            state.certified_snapshot = snapshot
            state.certified_execution_id = certified_execution_id
        object.__setattr__(brep, "graph", brep.to_dgl())
        return state, brep
