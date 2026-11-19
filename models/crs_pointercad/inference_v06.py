"""Shared free-running pointer/0.3 decoder for images and CAD prefixes.

No supervision record is accepted here.  B3's live grammar/CAD worker supplies
only current-state decisions and execution results; the predictor owns every
non-deterministic atom, pointer and value.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from .brep_bridge import load_prepared_state
from .contracts import PointerType
from .native_v05 import V06_GRAMMAR_SHA256, canonical_digest
from .sequence import LEGACY_ADAPTER_INSTRUCTION, Stage2QwenCollator
from .training_v05 import text_logits
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


MARKER_TO_KIND = {
    "<body_ptr>": "BODY",
    "<face_ptr>": "FACE",
    "<edge_ptr>": "EDGE",
    "<profile_ptr>": "PROFILE",
    "<sketch_reference_ptr>": "SKETCH_REFERENCE",
    "<resolved_geometry_ptr>": "RESOLVED_GEOMETRY",
}
ACTION_TOKEN_TYPES = {
    "<ss>": "Sketch",
    "<se>": "ExtrudeFeature",
    "<sr>": "RevolveFeature",
    "<sw>": "SweepFeature",
    "<sloft>": "LoftFeature",
    "<sm>": "MirrorFeature",
    "<sh>": "ShellFeature",
    "<sf>": "FilletFeature",
    "<sc>": "ChamferFeature",
    "<sbool>": "BooleanFeature",
    "<st>": "TransformFeature",
    "<ssplit>": "SplitFeature",
}
PROTOCOL = "pointer-v06-cad-worker-v1"
NUMERIC_FEEDBACK_FORMATS = ("raw", "sig6", "fixed3")


@dataclass(frozen=True)
class GenerationFailure(Exception):
    stage: str
    code: str
    detail: str
    summary: Mapping[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.stage}/{self.code}: {self.detail}"

    def as_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "code": self.code, "message": self.detail}


class GenerationTimeout(BaseException):
    """A request deadline that bypasses libraries' broad Exception handlers."""

    stage = "timeout"

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.failure = {
            "stage": self.stage,
            "code": "sample_wall_time",
            "message": f"sample exceeded {seconds:g}s wall-time limit",
        }

    def __str__(self) -> str:
        return self.failure["message"]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.failure)


@dataclass(frozen=True)
class GenerationResult:
    success: bool
    crs_path: str | None
    step_path: str | None
    trace_path: str
    result_bodies: tuple[str, ...]
    last_committed_state: Mapping[str, Any]
    failure: Mapping[str, Any] | None = None
    actions: tuple[Mapping[str, Any], ...] = ()
    timings: Mapping[str, Any] = field(default_factory=dict)


class _PhaseTimer:
    def __init__(self, telemetry, name: str, synchronize_cuda: bool):
        self.telemetry, self.name, self.synchronize_cuda = (
            telemetry,
            name,
            synchronize_cuda,
        )

    def __enter__(self):
        if self.synchronize_cuda:
            self.telemetry.synchronize()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_exc):
        if self.synchronize_cuda:
            self.telemetry.synchronize()
        self.telemetry.add_wall(self.name, time.perf_counter() - self.started)


class InferenceTelemetry:
    """Request-local wall and CUDA-event timings for one free-generation run."""

    def __init__(self, device: torch.device):
        self.device = device
        self.wall_seconds: dict[str, float] = {}
        self.worker_calls: list[dict[str, Any]] = []
        self.forward_events: list[tuple[Any, Any]] = []
        self.qwen_forward_count = 0
        self.qwen_forward_input_tokens = 0
        self.qwen_forward_context_tokens = 0
        self.qwen_hidden_reuse_count = 0
        self.qwen_forward_host_seconds = 0.0
        self.vision_forward_count = 0
        self.native_action_count = 0

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def measure(self, name: str, *, synchronize_cuda: bool = False):
        return _PhaseTimer(self, name, synchronize_cuda)

    def add_wall(self, name: str, seconds: float) -> None:
        self.wall_seconds[name] = self.wall_seconds.get(name, 0.0) + seconds

    def record_worker_call(
        self, operation: str, parent_seconds: float, worker_seconds: float | None
    ) -> None:
        self.worker_calls.append(
            {
                "operation": operation,
                "parent_seconds": parent_seconds,
                "worker_seconds": worker_seconds,
            }
        )

    def record_qwen_forward(
        self,
        tokens: int,
        started: float,
        event_start: Any | None,
        event_end: Any | None,
        *,
        context_tokens: int | None = None,
    ) -> None:
        self.qwen_forward_count += 1
        self.qwen_forward_input_tokens += tokens
        self.qwen_forward_context_tokens += (
            tokens if context_tokens is None else context_tokens
        )
        self.qwen_forward_host_seconds += time.perf_counter() - started
        if event_start is not None and event_end is not None:
            self.forward_events.append((event_start, event_end))

    def as_dict(self, *, synchronize_cuda: bool = True) -> dict[str, Any]:
        if synchronize_cuda:
            self.synchronize()
        completed_events = [
            (start, end)
            for start, end in self.forward_events
            if synchronize_cuda or end.query()
        ]
        qwen_gpu_seconds = (
            sum(start.elapsed_time(end) for start, end in completed_events) / 1000.0
        )
        worker_parent: dict[str, float] = {}
        worker_internal: dict[str, float] = {}
        for call in self.worker_calls:
            operation = call["operation"]
            worker_parent[operation] = (
                worker_parent.get(operation, 0.0) + call["parent_seconds"]
            )
            if call["worker_seconds"] is not None:
                worker_internal[operation] = (
                    worker_internal.get(operation, 0.0) + call["worker_seconds"]
                )
        grammar_ops = ("begin_action", "advance", "bind")
        return {
            "phase_wall_seconds": dict(sorted(self.wall_seconds.items())),
            "worker_parent_seconds_by_operation": dict(sorted(worker_parent.items())),
            "worker_internal_seconds_by_operation": dict(
                sorted(worker_internal.items())
            ),
            "cad_worker_startup_seconds": self.wall_seconds.get(
                "cad_worker_startup_seconds", 0.0
            ),
            "cad_worker_init_prefix_parent_seconds": worker_parent.get("init", 0.0),
            "cad_worker_init_prefix_internal_seconds": worker_internal.get("init", 0.0),
            "grammar_binding_worker_parent_seconds": sum(
                worker_parent.get(op, 0.0) for op in grammar_ops
            ),
            "grammar_binding_worker_internal_seconds": sum(
                worker_internal.get(op, 0.0) for op in grammar_ops
            ),
            "occ_commit_state_update_parent_seconds": worker_parent.get("commit", 0.0),
            "occ_commit_state_update_internal_seconds": worker_internal.get(
                "commit", 0.0
            ),
            "crs_step_export_parent_seconds": worker_parent.get("export", 0.0),
            "crs_step_export_internal_seconds": worker_internal.get("export", 0.0),
            "qwen_forward_count": self.qwen_forward_count,
            "qwen_forward_input_tokens": self.qwen_forward_input_tokens,
            "qwen_forward_context_tokens": self.qwen_forward_context_tokens,
            "qwen_hidden_reuse_count": self.qwen_hidden_reuse_count,
            "qwen_forward_host_seconds": self.qwen_forward_host_seconds,
            "qwen_forward_gpu_seconds": qwen_gpu_seconds
            if self.device.type == "cuda"
            else None,
            "qwen_forward_gpu_timing_complete": len(completed_events)
            == len(self.forward_events),
            "qwen_forward_input_positions_per_gpu_second": (
                self.qwen_forward_input_tokens / qwen_gpu_seconds
                if qwen_gpu_seconds > 0
                else None
            ),
            "vision_forward_count": self.vision_forward_count,
            "native_action_count": self.native_action_count,
        }


class CadWorkerClient:
    """One persistent local Python 3.11 worker, reused across every action."""

    def __init__(
        self,
        *,
        cad_python: str | Path,
        b3_source: str | Path,
        script: str | Path | None = None,
        telemetry: InferenceTelemetry | None = None,
        grammar_runtime: str = "reference",
    ):
        started = time.perf_counter()
        self.telemetry = telemetry
        self.b3_source = Path(b3_source).resolve()
        self.sketch_version = (
            "sketch-v2.2"
            if grammar_runtime == "sketch-v22"
            else ("sketch-v2.1" if grammar_runtime == "sketch-v2" else None)
        )
        self.script = Path(
            script
            or Path(__file__).resolve().parents[2] / "scripts/pointer_v06_cad_worker.py"
        ).resolve()
        environment = os.environ.copy()
        environment["POINTER_V06_B3_SOURCE"] = str(self.b3_source)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = subprocess.Popen(
            [
                str(cad_python),
                "-u",
                str(self.script),
                "--b3-source",
                str(self.b3_source),
                "--grammar-runtime",
                grammar_runtime,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        self.last_summary: dict[str, Any] = {}
        try:
            hello = self._read()
            if hello.get("sketch_version") != self.sketch_version:
                raise GenerationFailure(
                    "cad_worker", "sketch_version", "worker Sketch version differs"
                )
            if (
                hello.get("ok") is not True
                or hello.get("protocol") != PROTOCOL
                or hello.get("representation") != "pointer/0.3"
                or len(hello.get("grammar_labels", ())) != 121
                or canonical_digest(hello["grammar_labels"]) != V06_GRAMMAR_SHA256
                or hello.get("grammar_sha256") != V06_GRAMMAR_SHA256
            ):
                raise GenerationFailure(
                    "cad_worker",
                    "grammar_contract",
                    "worker does not expose canonical pointer/0.3",
                )
        except BaseException:
            # __enter__ has not run yet, so it cannot clean up an interrupted startup.
            self.close()
            raise
        self.grammar_labels = tuple(hello["grammar_labels"])
        if self.telemetry is not None:
            self.telemetry.add_wall(
                "cad_worker_startup_seconds", time.perf_counter() - started
            )

    def _read(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            stderr = (
                self.process.stderr.read()
                if self.process.stderr and self.process.poll() is not None
                else ""
            )
            raise GenerationFailure(
                "cad_worker",
                "worker_exited",
                stderr[-2000:] or "CAD worker closed its IPC stream",
            )
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise GenerationFailure("cad_worker", "protocol_json", line[:300]) from exc

    def request(self, operation: str, **payload: Any) -> dict[str, Any]:
        started = time.perf_counter()
        response = {}
        try:
            if self.process.poll() is not None or self.process.stdin is None:
                raise GenerationFailure(
                    "cad_worker", "worker_exited", "CAD worker is no longer running"
                )
            try:
                self.process.stdin.write(
                    json.dumps({"op": operation, **payload}, allow_nan=False) + "\n"
                )
                self.process.stdin.flush()
            except OSError as exc:
                raise GenerationFailure(
                    "cad_worker", "worker_exited", str(exc)
                ) from exc
            response = self._read()
        finally:
            worker_seconds = response.get("worker_internal_seconds")
            if self.telemetry is not None:
                self.telemetry.record_worker_call(
                    operation,
                    time.perf_counter() - started,
                    float(worker_seconds)
                    if isinstance(worker_seconds, (int, float))
                    else None,
                )
        if not response.get("ok"):
            self.last_summary = dict(response.get("summary", self.last_summary))
            failure = response.get("error", {})
            raise GenerationFailure(
                failure.get("stage", "cad_worker"),
                failure.get("code", "unknown"),
                failure.get("message", "unknown CAD worker failure"),
                self.last_summary,
            )
        result = response.get("result", {})
        result.pop("worker_internal_seconds", None)
        if "summary" in result:
            self.last_summary = dict(result["summary"])
        return result

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin is not None:
                    self.process.stdin.write(json.dumps({"op": "close"}) + "\n")
                    self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()

    def __enter__(self) -> "CadWorkerClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _external_key_dict(value: Any, kind: str) -> dict[str, Any]:
    actual_kind = getattr(value, "kind", kind)
    actual_kind = getattr(actual_kind, "value", actual_kind)
    owner = getattr(value, "owner", getattr(value, "value", None))
    index = getattr(value, "local_index", 0)
    return {"kind": actual_kind, "owner": owner, "local_index": index}


def _project_frame3(values: Sequence[float]) -> list[float]:
    """Keep the origin and project predicted axes to a right-handed frame."""
    frame = torch.tensor(values, dtype=torch.float64)
    if not bool(torch.isfinite(frame).all()):
        raise GenerationFailure("model", "nonfinite_record", "FRAME3")
    axes = frame[3:].reshape(3, 3)
    norms = torch.linalg.vector_norm(axes, dim=1)
    if bool((norms <= 1e-12).any()):
        raise GenerationFailure(
            "model", "degenerate_frame", "FRAME3 has a zero-length axis"
        )
    x, y, predicted_z = axes / norms[:, None]
    y = y - torch.dot(x, y) * x
    y_norm = torch.linalg.vector_norm(y)
    if float(y_norm) <= 1e-12:
        raise GenerationFailure(
            "model", "degenerate_frame", "FRAME3 x/y axes are parallel"
        )
    y = y / y_norm
    z = torch.linalg.cross(x, y)
    z = z / torch.linalg.vector_norm(z)
    if abs(float(torch.dot(z, predicted_z))) <= 1e-12:
        raise GenerationFailure("model", "degenerate_frame", "FRAME3 axes are coplanar")
    y = torch.linalg.cross(z, x)
    return [*values[:3], *x.tolist(), *y.tolist(), *z.tolist()]


from .selection import SelectionState, selection_role


class ModelPredictorV06:
    """Qwen decoding with request-local vision and optional action-local KV state."""

    def __init__(
        self,
        model,
        processor,
        grammar_labels: Sequence[str],
        *,
        max_qwen_tokens: int = 8192,
        max_text_subtokens: int = 96,
        telemetry: InferenceTelemetry | None = None,
        use_cache: bool = False,
        diagnose_sketch: bool = False,
        numeric_feedback_format: str = "raw",
        sketch_version: str | None = None,
    ):
        sketch_version = sketch_version or getattr(model, "sketch_version", None)
        self.model = model.eval()
        self.selection_state = SelectionState()
        self.grammar = {atom: index for index, atom in enumerate(grammar_labels)}
        if (
            len(self.grammar) != 121
            or canonical_digest(list(grammar_labels)) != V06_GRAMMAR_SHA256
        ):
            raise GenerationFailure(
                "model",
                "grammar_vocabulary",
                "model needs the ordered 121-label v0.6 grammar",
            )
        if model.grammar_head.out_features != 121 or model.numeric_profile != "v05":
            raise GenerationFailure(
                "model", "head_contract", "checkpoint heads are not canonical v0.6"
            )
        self.collator = Stage2QwenCollator(
            processor,
            grammar_vocabulary=self.grammar,
            stage2_conditioning="multiview_vlm",
            sketch_version=sketch_version,
        )
        self.sketch_version = sketch_version
        if sketch_version == "sketch-v2.2":
            from .numeric_v22 import require_operation_contract

            require_operation_contract(model)
        if sketch_version and getattr(model, "numeric_encoder", None) is None:
            raise ValueError("Sketch v2 inference requires NumericEncoder weights")
        self.tokenizer = self.collator.tokenizer
        self.device = next(model.parameters()).device
        self.max_qwen_tokens = max_qwen_tokens
        self.max_text_subtokens = max_text_subtokens
        self.telemetry = telemetry
        self.use_cache = use_cache
        self.diagnose_sketch = diagnose_sketch
        if numeric_feedback_format not in NUMERIC_FEEDBACK_FORMATS:
            raise ValueError(
                f"unsupported numeric feedback format: {numeric_feedback_format}"
            )
        self.numeric_feedback_format = numeric_feedback_format
        self._reset_cache()
        self.decisions: list[dict[str, Any]] = []
        self.generated_subtokens = 0
        self.text_generated_subtokens = 0
        self.numeric_source = None
        self.visual_forward_count = 0
        self.prefix_ids: list[int] = []
        self.prefix_embeddings = None
        self.action_ids: list[int] = []
        self.action_embeddings: list[torch.Tensor] = []
        self.feedback_events: list[tuple[int, torch.Tensor]] = []
        self.record_values: list[float] = []
        self.record_type: str | None = None
        self.action_atoms: list[str] = []
        self.last_numeric_intervention: dict[str, Any] | None = None

    @torch.no_grad()
    def prepare(self, images: Sequence[str | Path]) -> None:
        started = time.perf_counter()
        if len(images) != 8:
            raise GenerationFailure(
                "conditioning",
                "image_count",
                "exactly eight ordered target images are required",
            )
        record = {
            "conditioning": {
                "text": LEGACY_ADAPTER_INSTRUCTION,
                "source": "expanded9k_fixed_constant",
            },
            "image_paths": [str(Path(image).resolve()) for image in images],
        }
        try:
            (_, _, values, pixels, grid, visual, context) = (
                self.collator._conditioning_prefix(record)
            )
        except (OSError, TypeError, ValueError) as exc:
            raise GenerationFailure("conditioning", "images", str(exc)) from exc
        if len(values) >= self.max_qwen_tokens:
            raise GenerationFailure(
                "conditioning",
                "max_qwen_tokens",
                "eight-view prefix reached the Qwen token bound",
            )
        if self.telemetry is not None:
            self.telemetry.add_wall(
                "image_preprocess_seconds", time.perf_counter() - started
            )
        self.prefix_ids = values
        self.image_grid = grid.to(self.device)
        self.visual_positions = visual
        self.context_position = context
        before = self.model.vision_forward_count
        context = (
            self.telemetry.measure("vision_encode_seconds", synchronize_cuda=True)
            if self.telemetry is not None
            else nullcontext()
        )
        with context:
            self.visual_features = self.model.encode_visual(pixels, self.image_grid)
        self.visual_forward_count = self.model.vision_forward_count - before
        if self.visual_forward_count != 1:
            raise GenerationFailure(
                "conditioning",
                "visual_reuse",
                "eight views must be encoded once per request",
            )

    @torch.no_grad()
    def start_action(self, snapshot_path: str, _summary: Mapping[str, Any]) -> None:
        started = time.perf_counter()
        if not self.prefix_ids:
            raise GenerationFailure(
                "conditioning", "missing_images", "prepare eight target images first"
            )
        self._reset_cache()
        self.state, self.brep = load_prepared_state(snapshot_path)
        if self.telemetry is not None:
            self.telemetry.add_wall(
                "live_snapshot_load_seconds", time.perf_counter() - started
            )
        # A freshly exported live snapshot is ordered by the CAD worker's
        # CandidateKeys. Reuse the exact-bank path without any teacher target.
        self.state.certified_snapshot = self.state.active_brep_state
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda" and self.model.native_bf16_autocast
            else nullcontext()
        )
        timing = (
            self.telemetry.measure("native_uvnet_encode_seconds", synchronize_cuda=True)
            if self.telemetry is not None
            else nullcontext()
        )
        with timing, uvnet_bn_batch_stats(self.model, True), autocast:
            self.native_maps = self.model._native_maps((self.state,), [self.brep])[0]
        ids = torch.tensor(
            self.prefix_ids, dtype=torch.long, device=self.device
        ).unsqueeze(0)
        mask = torch.ones_like(ids)
        timing = (
            self.telemetry.measure(
                "state_embeddings_prepare_seconds", synchronize_cuda=True
            )
            if self.telemetry is not None
            else nullcontext()
        )
        with timing:
            self.prefix_embeddings, _ = self.model._prepare_embeddings(
                ids,
                self.state,
                attention_mask=mask,
                breps=[self.brep],
                native_maps=self.native_maps,
                image_grid_thw=self.image_grid,
                visual_token_positions=self.visual_positions,
                context_position=self.context_position,
                visual_features=self.visual_features,
            )
        self.action_ids = []
        self.action_embeddings = []
        self.feedback_events = []
        self.record_values = []
        self.record_type = None
        self.action_atoms = []
        self.last_numeric_intervention = None
        self.decisions = []
        self.banks: dict[str, Any] = {}
        self.selection_state = SelectionState.with_topology(
            self.brep, getattr(self.model, "pointer_topology", False)
        )

    def _reset_cache(self) -> None:
        # Native conditioning changes at each commit. Never reuse KV across actions.
        self._past_key_values = None
        self._cache_length = 0
        self._cache_hidden = None

    def _all_ids(self) -> list[int]:
        return self.prefix_ids + self.action_ids

    @torch.no_grad()
    def _append_ids(self, values: Sequence[int]) -> None:
        if (
            len(self.prefix_ids) + len(self.action_ids) + len(values)
            > self.max_qwen_tokens
        ):
            raise GenerationFailure(
                "decoder",
                "max_qwen_tokens",
                "Qwen context reached its external token bound",
            )
        ids = torch.tensor(
            list(values), dtype=torch.long, device=self.device
        ).unsqueeze(0)
        self.action_ids.extend(int(item) for item in values)
        self.generated_subtokens += len(values)
        self.action_embeddings.append(self.model.base_model.get_input_embeddings()(ids))

    def _append_atom(
        self, atom: str, *, encoded_ids: Sequence[int] | None = None
    ) -> None:
        self._append_ids(
            self.collator._encode_atom(atom) if encoded_ids is None else encoded_ids
        )
        self.action_atoms.append(atom)

    def _sketch_coordinate_role(self, kind: str, record_type: str | None) -> str | None:
        # The diagnostic formatting is deliberately limited to scalar LENGTH
        # values inside local Sketch geometry. Structured Record values and
        # non-Sketch dimensions retain the default training serialization.
        if (
            record_type is not None
            or kind != "LENGTH"
            or not self.action_atoms
            or self.action_atoms[0] != "<ss>"
            or "<sx>" not in self.action_atoms
        ):
            return None
        curve_start = len(self.action_atoms) - 1 - self.action_atoms[::-1].index("<sx>")
        tail = self.action_atoms[curve_start:]
        # An unambiguous live Line production has exactly four 2D endpoint
        # LENGTH slots. Do not quantize radii, tiny dimensions in other curve
        # types, reference geometry, frame records or arbitrary LENGTH fields.
        if (
            len(tail) not in (3, 5, 7, 9)
            or tail[1] != "<line>"
            or any(tail[index] != "<lv>" for index in range(2, len(tail), 2))
        ):
            return None
        scalar_index = (len(tail) - 3) // 2
        line_roles = ("start_point.x", "start_point.y", "end_point.x", "end_point.y")
        curve_index = self.action_atoms.count("<sx>") - 1
        return f"sketch.local_curves[{curve_index}].{line_roles[scalar_index]}"

    def _format_numeric_feedback(self, value: float) -> str:
        if self.numeric_feedback_format == "raw":
            return repr(float(value))
        if self.numeric_feedback_format == "sig6":
            return format(value, ".6g")
        if self.numeric_feedback_format == "fixed3":
            return format(value, ".3f")
        raise GenerationFailure(
            "decoder", "numeric_feedback_format", self.numeric_feedback_format
        )

    def _token_pieces(self, ids: Sequence[int]) -> list[str] | None:
        convert = getattr(self.tokenizer, "convert_ids_to_tokens", None)
        if convert is None:
            return None
        pieces = convert(list(ids))
        return [pieces] if isinstance(pieces, str) else list(pieces)

    @torch.no_grad()
    def _hidden(self) -> torch.Tensor:
        length = len(self.prefix_ids) + len(self.action_ids)
        start = self._cache_length if self.use_cache else 0
        if self.use_cache and start == length and self._cache_hidden is not None:
            if self.telemetry is not None:
                self.telemetry.qwen_hidden_reuse_count += 1
            return self._cache_hidden
        ids = torch.tensor(
            self._all_ids(), dtype=torch.long, device=self.device
        ).unsqueeze(0)
        mask = torch.ones_like(ids)
        embeddings = torch.cat(
            (self.prefix_embeddings, *self.action_embeddings), dim=1
        )[:, start:, :]
        if self.feedback_events:
            embeddings = embeddings.clone()
            for boundary, vector in self.feedback_events:
                if boundary < length:
                    embeddings[:, max(0, boundary - start) :, :] += vector.to(
                        embeddings.dtype
                    )
        positions = self.model._vlm_position_ids(ids, mask, self.image_grid)
        if positions is not None:
            # Slice the full multimodal MRoPE positions; cache_position is a
            # separate, physical token offset and must not replace MRoPE.
            positions = positions[..., start:]
        event_start = event_end = None
        if self.telemetry is not None and self.device.type == "cuda":
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        started = time.perf_counter()
        kwargs = (
            {
                "past_key_values": self._past_key_values,
                "use_cache": True,
                "cache_position": torch.arange(start, length, device=self.device),
            }
            if self.use_cache
            else {}
        )
        output = self.model._backbone_forward(embeddings, mask, positions, **kwargs)
        if event_end is not None:
            event_end.record()
        if self.telemetry is not None:
            self.telemetry.record_qwen_forward(
                length - start, started, event_start, event_end, context_tokens=length
            )
        hidden = output.last_hidden_state[0, -1]
        if self.use_cache:
            past = getattr(output, "past_key_values", None)
            if past is None:
                raise GenerationFailure(
                    "decoder",
                    "kv_cache_missing",
                    "backbone did not return past_key_values",
                )
            self._past_key_values, self._cache_length, self._cache_hidden = (
                past,
                length,
                hidden,
            )
        return hidden

    @staticmethod
    def _record_for(
        atom: str, choices: Sequence[str], prior: Sequence[str]
    ) -> str | None:
        if atom == "<frame>":
            return "FRAME3"
        if atom == "<plane>":
            return "PLANE3"
        if atom == "<vec>":
            return "VECTOR3"
        if (
            atom == "<line>"
            and prior
            and prior[0] == "<st>"
            and "RotateTransform" in prior
        ):
            return "AXIS3"
        if atom == "<pt>" and "<line>" in choices:
            return "POINT3"
        if atom == "<dir>" and "NONE" in choices and prior and prior[0] == "<ss>":
            return "DIRECTION3"
        return None

    @torch.no_grad()
    def grammar_atom(self, choices: Sequence[str]) -> str:
        if not choices:
            raise GenerationFailure(
                "grammar", "no_legal_atom", "live grammar has no legal continuation"
            )
        if any(atom not in self.grammar for atom in choices):
            raise GenerationFailure(
                "grammar",
                "unknown_atom",
                "worker emitted an atom outside checkpoint inventory",
            )
        diagnostics = None
        if len(choices) == 1:
            chosen = choices[0]
        else:
            hidden = self._hidden().to(self.model.grammar_head.weight.dtype)
            logits = self.model.grammar_head(hidden).float()
            indices = torch.tensor(
                [self.grammar[atom] for atom in choices], device=logits.device
            )
            selected = logits[indices]
            if not bool(torch.isfinite(selected).all()):
                raise GenerationFailure(
                    "model", "nonfinite_grammar", "grammar logits are not finite"
                )
            chosen = choices[int(selected.argmax())]
            if (
                self.diagnose_sketch
                and self.action_atoms
                and self.action_atoms[0] == "<ss>"
                and ("<sx>" in choices or "<line>" in choices)
            ):
                # Only existing ambiguous sketch decisions; no extra forward or
                # new synchronization per token is introduced for diagnostics.
                cpu_logits = selected.detach().cpu()
                values = cpu_logits.tolist()
                probabilities = cpu_logits.softmax(-1).tolist()
                order = sorted(range(len(choices)), key=lambda i: -values[i])
                rows = [
                    {
                        "atom": choices[i],
                        "logit": values[i],
                        "legal_probability": probabilities[i],
                        "rank": rank,
                    }
                    for rank, i in enumerate(order, 1)
                ]
                by_atom = {row["atom"]: row for row in rows}
                exits = (
                    [atom for atom in choices if atom != "<sx>"]
                    if "<sx>" in choices
                    else []
                )
                diagnostics = {
                    "site": "curve_list" if "<sx>" in choices else "curve_type",
                    "action_atom_position": len(self.action_atoms),
                    "qwen_context_tokens": len(self._all_ids()),
                    "lines_so_far": self.action_atoms.count("<line>"),
                    "legal_logits": rows,
                    "continue_minus_best_exit_logit": (
                        by_atom["<sx>"]["logit"]
                        - max(by_atom[atom]["logit"] for atom in exits)
                        if exits
                        else None
                    ),
                }
        prior = tuple(self.action_atoms)
        self._append_atom(chosen)
        self.decisions.append(
            {
                "category": "grammar",
                "choices": list(choices),
                "prediction": chosen,
                **(
                    {"sketch_diagnostic": diagnostics}
                    if diagnostics is not None
                    else {}
                ),
            }
        )
        record_type = (
            None if self.record_values else self._record_for(chosen, choices, prior)
        )
        if record_type is not None:
            hidden = self._hidden().to(
                self.model.numeric_heads.records[record_type].weight.dtype
            )
            values = (
                self.model.numeric_heads.records[record_type](hidden).float().tolist()
            )
            if not all(math.isfinite(value) for value in values):
                raise GenerationFailure("model", "nonfinite_record", record_type)
            if getattr(self.model, "numeric_target_config", None):
                from .numeric_v2 import record_roles

                values = self.model.numeric_target_config.decode(
                    torch.tensor(values), record_roles(record_type)
                ).tolist()
            if record_type == "FRAME3":
                values = _project_frame3(values)
            self.record_values = values
            self.record_type = record_type
            self.decisions.append(
                {"category": "record", "record_type": record_type, "values": values[:]}
            )
        return chosen

    def deterministic_atom(self, atom: str) -> None:
        self._append_atom(atom)
        self.decisions.append({"category": "deterministic_id", "prediction": atom})

    def _append_numeric_feedback(
        self, atom: str, role: str, structured_context=None
    ) -> None:
        slot_ids = self.collator._encode_atom(" ")
        if len(slot_ids) != 1:
            raise ValueError("v2 feedback requires one existing space token")
        self._append_atom(atom, encoded_ids=slot_ids)
        self.action_embeddings[-1] = (
            self.model.numeric_encoder([float(atom)], [role])
            .unsqueeze(0)
            .to(self.action_embeddings[-1].dtype)
        )
        if self.sketch_version == "sketch-v2.2":
            from scripts.sketch_v22_codec import ROLES

            if structured_context is None:
                structured_context = {
                    "role": {
                        "length": "signed_length",
                        "integer": "count",
                        "angle": "angle",
                        "direction": "direction",
                        "weight": "positive_weight",
                        "knot": "knot_initial",
                    }.get(role, "dimensionless")
                }
            idx = torch.tensor(
                [ROLES.index(structured_context["role"])], device=self.device
            )
            self.action_embeddings[-1] += (
                self.model.numeric_v22_heads.role_feedback(idx)
                .unsqueeze(0)
                .to(self.action_embeddings[-1].dtype)
            )

    @torch.no_grad()
    def forced_atoms(self, atoms: Sequence[str], *, numeric_slots=None) -> None:
        slots = {s["position"]: s for s in numeric_slots or ()}
        if getattr(self, "sketch_version", None) and numeric_slots is None and atoms:
            raise ValueError("v2 candidate geometry requires causal numeric metadata")
        for i, atom in enumerate(atoms):
            if getattr(self, "sketch_version", None) and i in slots:
                self._append_numeric_feedback(
                    atom, slots[i]["numeric_role"], slots[i].get("structured_context")
                )
            else:
                self._append_atom(atom)
            self.decisions.append(
                {"category": "candidate_binding_geometry", "prediction": atom}
            )

    @torch.no_grad()
    def pointer(self, kind: str, role: str) -> dict[str, Any]:
        pointer_type = PointerType("PTR_" + kind)
        bank = self.banks.get(kind)
        if bank is None:
            bank = self.model.candidate_view(
                self.state, pointer_type, native_maps=self.native_maps
            )
            self.banks[kind] = bank
        if not len(bank):
            raise GenerationFailure(
                "pointer", "empty_bank", f"{kind} has no current candidates"
            )
        hidden = self._hidden()
        scores = self.model.query_heads.score(hidden, bank, pointer_type).float()
        if len(scores) != len(bank) or not bool(torch.isfinite(scores).all()):
            raise GenerationFailure("model", "nonfinite_pointer", kind)
        semantic_role = selection_role(
            self.action_atoms[0], role, kind, getattr(self.state, "action_index", 0)
        )
        valid = torch.ones_like(scores, dtype=torch.bool)
        if getattr(self.model, "pointer_no_repeat", False):
            try:
                scores, valid = self.selection_state.mask_scores(
                    scores, bank, semantic_role
                )
            except ValueError as exc:
                raise GenerationFailure(
                    "pointer", "selection_exhausted", str(exc)
                ) from exc
        index = int(scores.argmax().item())
        if getattr(self.model, "pointer_no_repeat", False):
            self.selection_state.observe(bank, semantic_role, index, enforce=True)
        key = _external_key_dict(bank.index_to_external(index), kind)
        self.decisions.append(
            {
                "category": "typed_pointer",
                "kind": kind,
                "role": role,
                "candidate_index": index,
                "candidate_count": len(bank),
                "key": key,
                "selection_scope": semantic_role.scope,
                "legal_count": int(valid.sum()),
            }
        )
        if self.model.feedback is not None:
            boundary = len(self._all_ids())  # after the marker's final Qwen subtoken
            if self.use_cache and boundary < self._cache_length:
                raise GenerationFailure(
                    "decoder",
                    "kv_feedback_boundary",
                    "pointer feedback would alter cached tokens",
                )
            self.feedback_events.append(
                (boundary, self.model.feedback_for(pointer_type, bank, index))
            )
        return {"index": index, "key": key}

    @torch.no_grad()
    def numeric_atom(
        self,
        kind: str,
        *,
        numeric_override: Callable[[int, str, str], Mapping[str, Any] | None]
        | None = None,
        numeric_role: str | None = None,
        structured_context=None,
    ) -> str:
        record_type = self.record_type
        if self.record_values:
            value = self.record_values.pop(0)
            if not self.record_values:
                self.record_type = None
        else:
            hidden = self._hidden().to(self.model.numeric_heads.scalar.weight.dtype)
            integer_head = getattr(self.model, "numeric_integer_head", None)
            if kind == "INTEGER" and integer_head is not None:
                prediction = (
                    integer_head(hidden.to(integer_head.weight.dtype))
                    .float()
                    .argmax(-1)
                    .reshape(1)
                    .float()
                )
            else:
                prediction = self.model.numeric_heads.scalar(hidden).float().reshape(1)
            if getattr(self.model, "numeric_target_config", None) and not (
                kind == "INTEGER" and integer_head is not None
            ):
                from .numeric_v2 import numeric_role as role_for

                prediction = self.model.numeric_target_config.decode(
                    prediction, [numeric_role or role_for(kind)]
                )
            value = float(prediction.item())
            if self.sketch_version == "sketch-v2.2":
                if structured_context is None:
                    raise GenerationFailure(
                        "grammar", "numeric_context", "v2.2 context missing"
                    )
                from .numeric_v22 import decode_site

                raw = self.model.numeric_heads.scalar(hidden).float().reshape(1)
                try:
                    decoded, detail = decode_site(
                        self.model, hidden, raw.item(), structured_context
                    )
                except (ValueError, OverflowError) as e:
                    raise GenerationFailure(
                        "model", "structured_numeric", str(e)
                    ) from e
                if decoded is not None:
                    value = decoded
                self.decisions.append({"category": "numeric_payload", **detail})
        if not math.isfinite(value):
            raise GenerationFailure("model", "nonfinite_scalar", kind)
        if kind == "INTEGER":
            minimum = 1 if "<result_bodies>" in self.action_atoms else 0
            predicted_atom = (
                str(round(value))
                if getattr(self.model, "numeric_target_config", None)
                else str(max(minimum, round(value)))
            )
        else:
            predicted_atom = repr(float(value))
        atom_position = len(self.action_atoms)
        override = (
            numeric_override(atom_position, kind, predicted_atom)
            if numeric_override
            else None
        )
        if getattr(self, "sketch_version", None):
            from .numeric_v2 import numeric_role as role_for

            atom = (
                str(override.get("replacement", predicted_atom))
                if override
                else predicted_atom
            )
            role = numeric_role or role_for(kind)
            self._append_numeric_feedback(atom, role, structured_context)
            self.numeric_source = record_type or "scalar"
            self.decisions.append(
                {
                    "category": "numeric",
                    "numeric_kind": kind,
                    "numeric_role": role,
                    "record_type": self.numeric_source,
                    "model_value": predicted_atom,
                    "value": atom,
                    "feedback_positions": 1,
                    "sketch_version": self.sketch_version,
                }
            )
            return atom
        atom = predicted_atom
        intervention_trace = None
        self.last_numeric_intervention = None
        if override is not None:
            atom = str(override.get("replacement", predicted_atom))
            model_ids = self.collator._encode_atom(predicted_atom)
            context_ids = self.collator._encode_atom(atom)
            context_start = len(self._all_ids())
            self._append_atom(atom, encoded_ids=context_ids)
            actual_context_ids = self._all_ids()[
                context_start : context_start + len(context_ids)
            ]
            if actual_context_ids != context_ids:
                raise GenerationFailure(
                    "decoder",
                    "numeric_override_writeback",
                    "written numeric Subtokens differ from the requested replacement",
                )

            intervention_trace = {
                **dict(override),
                "numeric_kind": kind,
                "model_value": predicted_atom,
                "written_value": atom,
                "replacement_applied": atom != predicted_atom
                or bool(override.get("replace_even_if_equal")),
                "value_changed": atom != predicted_atom,
                "model_subtoken_count": len(model_ids),
                "model_subtoken_ids": model_ids,
                "model_subtokens": self._token_pieces(model_ids),
                "written_subtoken_count": len(context_ids),
                "written_context_subtoken_ids": context_ids,
                "written_context_subtokens": self._token_pieces(context_ids),
                "written_context_start": context_start,
                "written_context_end": context_start + len(context_ids),
            }
            self.last_numeric_intervention = intervention_trace
        elif self.numeric_feedback_format != "raw" and record_type is None:
            feedback_role = self._sketch_coordinate_role(kind, record_type)
            atom = (
                self._format_numeric_feedback(value)
                if feedback_role
                else predicted_atom
            )
            model_ids = self.collator._encode_atom(predicted_atom)
            context_ids = self.collator._encode_atom(atom)
            context_start = len(self._all_ids())
            self._append_atom(atom, encoded_ids=context_ids)
            actual_context_ids = self._all_ids()[
                context_start : context_start + len(context_ids)
            ]
            if actual_context_ids != context_ids:
                raise GenerationFailure(
                    "decoder",
                    "numeric_feedback_writeback",
                    "written numeric Subtokens differ from formatted feedback",
                )
            intervention_trace = {
                "format": self.numeric_feedback_format,
                "scope": "sketch_line_coordinates",
                "applied": feedback_role is not None,
                "role": feedback_role or f"unformatted_scalar.{kind}",
                "raw_value": value,
                "rounded_to_zero": bool(value != 0 and float(atom) == 0),
                "numeric_kind": kind,
                "model_value": predicted_atom,
                "written_value": atom,
                "value_changed": atom != predicted_atom,
                "model_subtoken_count": len(model_ids),
                "model_subtoken_ids": model_ids,
                "model_subtokens": self._token_pieces(model_ids),
                "written_subtoken_count": len(context_ids),
                "written_context_subtoken_ids": context_ids,
                "written_context_subtokens": self._token_pieces(context_ids),
                "written_context_start": context_start,
                "written_context_end": context_start + len(context_ids),
            }
        else:
            self._append_atom(atom)
        self.numeric_source = record_type or "scalar"
        self.decisions.append(
            {
                "category": "numeric",
                "numeric_kind": kind,
                "record_type": self.numeric_source,
                "model_value": predicted_atom,
                "value": atom,
                "numeric_feedback_format": self.numeric_feedback_format,
                **(
                    {"numeric_intervention": intervention_trace}
                    if override is not None and intervention_trace is not None
                    else {}
                ),
                **(
                    {"numeric_feedback": intervention_trace}
                    if override is None and intervention_trace is not None
                    else {}
                ),
            }
        )
        return atom

    @torch.no_grad()
    def text_atom(self) -> str:
        text_ids: list[int] = []
        for _ in range(self.max_text_subtokens):
            logits = text_logits(self.model, self._hidden()).float()
            if not bool(torch.isfinite(logits).all()):
                raise GenerationFailure(
                    "model", "nonfinite_text", "TEXT logits are not finite"
                )
            token = int(logits.argmax().item())
            text_ids.append(token)
            self.text_generated_subtokens += 1
            self._append_ids((token,))
            raw = self.tokenizer.decode(
                text_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            try:
                value = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(value, str) and value:
                self.action_atoms.append(raw)
                self.decisions.append(
                    {
                        "category": "text",
                        "prediction": value,
                        "qwen_subtokens": len(text_ids),
                    }
                )
                return raw
        raise GenerationFailure(
            "model",
            "text_termination",
            "TEXT did not form a JSON string within its bound",
        )


class CausalDecoderV06:
    """One action loop shared by both public inference entrypoints."""

    def __init__(
        self,
        worker: CadWorkerClient,
        predictor,
        *,
        max_actions: int = 64,
        max_atoms_per_action: int = 4096,
        telemetry: InferenceTelemetry | None = None,
    ):
        if max_actions < 1 or max_atoms_per_action < 0:
            raise ValueError(
                "max_actions must be positive; max_atoms_per_action must be nonnegative (0 disables it)"
            )
        self.worker = worker
        self.predictor = predictor
        if getattr(worker, "sketch_version", None) != getattr(
            predictor, "sketch_version", None
        ):
            raise ValueError("worker and predictor Sketch versions differ")
        self.max_actions = max_actions
        self.max_atoms_per_action = max_atoms_per_action
        self.telemetry = telemetry

    def run(
        self,
        images: Sequence[str | Path],
        output_dir: str | Path,
        *,
        prefix_crs: str | Path | None = None,
        prefix_actions: int | None = None,
    ) -> GenerationResult:
        if len(images) != 8:
            raise ValueError(
                "both inference entrypoints require eight ordered target images"
            )
        destination = Path(output_dir).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        actions: list[dict[str, Any]] = []
        failure = None
        exported = None
        initialized = None
        prefix_action_count = 0
        action = None
        action_started = None
        trace_path = destination / "generation-trace.json"

        def finish_action_timing(*, synchronize_cuda: bool = True):
            if action is None or action_started is None or self.telemetry is None:
                return
            if synchronize_cuda:
                self.telemetry.synchronize()
            action["timings"] = {
                "action_wall_seconds": time.perf_counter() - action_started,
                "gpu_completion_synchronized": synchronize_cuda,
                "phase_wall_seconds": {
                    key: value - phase_before.get(key, 0.0)
                    for key, value in self.telemetry.wall_seconds.items()
                },
                "qwen_forward_count": self.telemetry.qwen_forward_count - qwen_before,
            }

        def write_trace(*, partial: bool = False, timings=None):
            termination = (
                "in_progress"
                if failure is None and partial
                else "predicted_em"
                if failure is None
                else "timeout"
                if failure.get("stage") == "timeout"
                else "external_length_limit"
                if failure.get("code")
                in {
                    "max_actions",
                    "max_atoms_per_action",
                    "max_qwen_tokens",
                    "text_termination",
                }
                else "execution_failure"
                if failure.get("stage")
                in {"execution", "semantic_validation", "selection_resolution"}
                else "worker_failure"
                if failure.get("stage") in {"cad_worker", "cad_worker_init"}
                else "prediction_or_grammar_failure"
            )
            trace = {
                "representation": "pointer/0.3",
                "supervision": "0.6-causal-generative",
                "mode": "continue_from_state" if prefix_crs else "image_to_cad",
                "images": [str(Path(image).resolve()) for image in images],
                "prefix_crs": str(Path(prefix_crs).resolve()) if prefix_crs else None,
                "prefix_actions": prefix_actions,
                "prefix_action_count": prefix_action_count,
                "actions": actions,
                "last_committed_state": self.worker.last_summary,
                "failure": failure,
                "termination_reason": termination,
                "export": exported,
                "in_progress": partial,
                "timings": timings or {},
            }
            temporary = trace_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(trace, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(trace_path)

        try:
            initialized = self.worker.request(
                "init",
                prefix_crs=str(Path(prefix_crs).resolve()) if prefix_crs else None,
                prefix_actions=prefix_actions,
            )
            prefix_action_count = initialized["summary"]["action_index"]
            write_trace(partial=True)
            self.predictor.prepare(images)
            if self.telemetry is not None:
                self.telemetry.vision_forward_count = getattr(
                    self.predictor, "visual_forward_count", 0
                )
            for _ in range(self.max_actions):
                action = None
                action_started = time.perf_counter()
                phase_before = (
                    dict(self.telemetry.wall_seconds)
                    if self.telemetry is not None
                    else {}
                )
                qwen_before = (
                    self.telemetry.qwen_forward_count
                    if self.telemetry is not None
                    else 0
                )
                opened = self.worker.request("begin_action")
                action = {
                    "index": opened["summary"]["action_index"],
                    "atoms": [],
                    "pointers": [],
                    "committed": False,
                    "commit_attempted": False,
                    "decisions": [],
                }
                actions.append(action)
                self.predictor.start_action(opened["snapshot"], opened["summary"])
                if self.telemetry is not None:
                    self.telemetry.native_action_count += 1
                response = opened
                write_trace(partial=True)
                _atom_count = 0
                while (
                    self.max_atoms_per_action <= 0
                    or _atom_count < self.max_atoms_per_action
                ):
                    decision = response.get("decision")
                    if decision is None:
                        raise GenerationFailure(
                            "grammar",
                            "missing_decision",
                            "action ended without <es> or <em>",
                        )
                    category = decision["category"]
                    decision_started = time.perf_counter()
                    if category == "grammar":
                        choices = tuple(
                            atom
                            for atom in decision["choices"]
                            if atom not in MARKER_TO_KIND
                            or opened["summary"]["candidate_counts"][
                                MARKER_TO_KIND[atom]
                            ]
                            > 0
                        )
                        if (
                            not action["atoms"]
                            and opened["summary"]["action_index"] == 0
                            and not any(opened["summary"]["candidate_counts"].values())
                            and "<ss>" in choices
                        ):
                            choices = ("<ss>",)
                        atom = self.predictor.grammar_atom(choices)
                    elif category == "deterministic_id":
                        choices = decision["choices"]
                        if len(choices) != 1:
                            raise GenerationFailure(
                                "grammar",
                                "deterministic_id",
                                "ID allocation is ambiguous",
                            )
                        atom = choices[0]
                        self.predictor.deterministic_atom(atom)
                    elif category == "numeric":
                        numeric_kwargs = (
                            {"numeric_role": decision["numeric_role"]}
                            if decision.get("numeric_role")
                            else {}
                        )
                        if decision.get("structured_context") is not None:
                            numeric_kwargs["structured_context"] = decision[
                                "structured_context"
                            ]
                        atom = self.predictor.numeric_atom(
                            decision["numeric_kind"], **numeric_kwargs
                        )
                    elif category == "text":
                        atom = self.predictor.text_atom()
                    else:
                        raise GenerationFailure(
                            "grammar", "decision_type", f"unexpected {category}"
                        )
                    if self.telemetry is not None:
                        self.telemetry.add_wall(
                            "prediction_host_seconds",
                            time.perf_counter() - decision_started,
                        )
                    action["decisions"].append(
                        {
                            "category": category,
                            "atom": atom,
                            "numeric_kind": decision.get("numeric_kind"),
                            "record_type": getattr(
                                self.predictor, "numeric_source", None
                            )
                            if category == "numeric"
                            else None,
                        }
                    )
                    action["atoms"].append(atom)
                    if len(action["atoms"]) == 1:
                        action["predicted_feature_token"] = atom
                        action["predicted_feature_type"] = ACTION_TOKEN_TYPES.get(atom)
                    response = self.worker.request("advance", atom=atom)
                    if response.get("grammar_runtime") is not None:
                        action["worker_grammar_runtime"] = response["grammar_runtime"]
                    pending = response.get("decision")
                    if pending is not None and pending["category"] == "pointer":
                        decision_started = time.perf_counter()
                        selection = self.predictor.pointer(
                            pending["kind"], pending["role"]
                        )
                        if self.telemetry is not None:
                            self.telemetry.add_wall(
                                "prediction_host_seconds",
                                time.perf_counter() - decision_started,
                            )
                        pointer_trace = {
                            "position": pending["position"],
                            "kind": pending["kind"],
                            "role": pending["role"],
                            "index": selection["index"],
                            "key": selection["key"],
                            "bound": False,
                        }
                        action["pointers"].append(pointer_trace)
                        bound = self.worker.request(
                            "bind",
                            kind=pending["kind"],
                            index=selection["index"],
                            key=selection["key"],
                        )
                        forced = bound["forced_atoms"]
                        if getattr(self.predictor, "sketch_version", None):
                            self.predictor.forced_atoms(
                                forced, numeric_slots=bound.get("forced_numeric_slots")
                            )
                        else:
                            self.predictor.forced_atoms(forced)
                        action["atoms"].extend(forced)
                        pointer_trace.update(key=bound["external_key"], bound=True)
                        response = bound
                    if _atom_count % 16 == 0:
                        action["predictor_trace"] = getattr(
                            self.predictor, "decisions", []
                        )
                        write_trace(partial=True)
                    if atom == "<es>" and "<result_bodies>" not in action["atoms"]:
                        action["commit_attempted"] = True
                        committed = self.worker.request("commit", final=False)
                        action["committed"] = True
                        action["feature_type"] = committed["feature"]["type"]
                        action["feature_id"] = committed["feature_id"]
                        action["body_outputs"] = committed["feature"].get(
                            "body_outputs", []
                        )
                        break
                    if atom == "<em>":
                        action["commit_attempted"] = True
                        committed = self.worker.request("commit", final=True)
                        action["committed"] = True
                        action["feature_type"] = committed["feature"]["type"]
                        action["feature_id"] = committed["feature_id"]
                        action["body_outputs"] = committed["feature"].get(
                            "body_outputs", []
                        )
                        exported = self.worker.request(
                            "export", output_dir=str(destination), partial=False
                        )
                        break
                    _atom_count += 1
                else:
                    raise GenerationFailure(
                        "decoder",
                        "max_atoms_per_action",
                        "action reached its external atom bound",
                    )
                finish_action_timing()
                action["predictor_trace"] = getattr(self.predictor, "decisions", [])
                write_trace(partial=True)
                if exported is not None:
                    break
            else:
                raise GenerationFailure(
                    "decoder",
                    "max_actions",
                    "program did not predict <em> within its action bound",
                )
        except (GenerationFailure, GenerationTimeout) as exc:
            failure = exc.as_dict()
            if action is not None:
                action["failure"] = failure
                action["predictor_trace"] = getattr(self.predictor, "decisions", [])
                finish_action_timing(
                    synchronize_cuda=not isinstance(exc, GenerationTimeout)
                )
            write_trace(partial=True)
            # A timed-out worker may still be inside OCC; do not issue another
            # blocking RPC after its request deadline has expired.
            if exc.stage != "timeout":
                try:
                    exported = self.worker.request(
                        "export", output_dir=str(destination), partial=True
                    )
                except GenerationFailure:
                    exported = None
        timed_out = bool(failure and failure.get("stage") == "timeout")
        timings = (
            self.telemetry.as_dict(synchronize_cuda=not timed_out)
            if self.telemetry is not None
            else {}
        )
        timings["generated_qwen_subtokens"] = getattr(
            self.predictor, "generated_subtokens", None
        )
        timings["text_generated_qwen_subtokens"] = getattr(
            self.predictor, "text_generated_subtokens", None
        )
        write_trace(timings=timings)
        return GenerationResult(
            failure is None,
            exported.get("crs") if exported else None,
            exported.get("step") if exported else None,
            str(trace_path),
            tuple(exported.get("result_bodies", ())) if exported else (),
            self.worker.last_summary,
            failure,
            tuple(actions),
            timings,
        )


def image_to_cad(
    images: Sequence[str | Path],
    output_dir: str | Path,
    *,
    predictor,
    cad_python: str | Path,
    b3_source: str | Path,
    max_actions: int = 64,
    max_atoms_per_action: int = 4096,
    telemetry: InferenceTelemetry | None = None,
    grammar_runtime: str = "reference",
) -> GenerationResult:
    with CadWorkerClient(
        cad_python=cad_python,
        b3_source=b3_source,
        telemetry=telemetry,
        grammar_runtime=grammar_runtime,
    ) as worker:
        return CausalDecoderV06(
            worker,
            predictor,
            max_actions=max_actions,
            max_atoms_per_action=max_atoms_per_action,
            telemetry=telemetry,
        ).run(images, output_dir)


def continue_from_state(
    images: Sequence[str | Path],
    prefix_crs: str | Path,
    output_dir: str | Path,
    *,
    predictor,
    cad_python: str | Path,
    b3_source: str | Path,
    prefix_actions: int | None = None,
    max_actions: int = 64,
    max_atoms_per_action: int = 4096,
    telemetry: InferenceTelemetry | None = None,
    grammar_runtime: str = "reference",
) -> GenerationResult:
    with CadWorkerClient(
        cad_python=cad_python,
        b3_source=b3_source,
        telemetry=telemetry,
        grammar_runtime=grammar_runtime,
    ) as worker:
        return CausalDecoderV06(
            worker,
            predictor,
            max_actions=max_actions,
            max_atoms_per_action=max_atoms_per_action,
            telemetry=telemetry,
        ).run(images, output_dir, prefix_crs=prefix_crs, prefix_actions=prefix_actions)
