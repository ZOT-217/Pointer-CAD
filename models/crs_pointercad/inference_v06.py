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
from typing import Any, Mapping, Sequence

import torch

from .brep_bridge import load_prepared_state
from .contracts import PointerType
from .native_v05 import V06_GRAMMAR_SHA256, canonical_digest
from .sequence import LEGACY_ADAPTER_INSTRUCTION, Stage2QwenCollator
from .training_v05 import text_logits
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


MARKER_TO_KIND = {
    "<body_ptr>": "BODY", "<face_ptr>": "FACE", "<edge_ptr>": "EDGE",
    "<profile_ptr>": "PROFILE", "<sketch_reference_ptr>": "SKETCH_REFERENCE",
    "<resolved_geometry_ptr>": "RESOLVED_GEOMETRY",
}
PROTOCOL = "pointer-v06-cad-worker-v1"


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


class CadWorkerClient:
    """One persistent local Python 3.11 worker, reused across every action."""

    def __init__(self, *, cad_python: str | Path, b3_source: str | Path,
                 script: str | Path | None = None):
        self.b3_source = Path(b3_source).resolve()
        self.script = Path(script or Path(__file__).resolve().parents[2] /
                           "scripts/pointer_v06_cad_worker.py").resolve()
        environment = os.environ.copy()
        environment["POINTER_V06_B3_SOURCE"] = str(self.b3_source)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = subprocess.Popen(
            [str(cad_python), "-u", str(self.script), "--b3-source", str(self.b3_source)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=environment,
        )
        self.last_summary: dict[str, Any] = {}
        hello = self._read()
        if (hello.get("ok") is not True or hello.get("protocol") != PROTOCOL or
                hello.get("representation") != "pointer/0.3" or
                len(hello.get("grammar_labels", ())) != 121 or
                canonical_digest(hello["grammar_labels"]) != V06_GRAMMAR_SHA256 or
                hello.get("grammar_sha256") != V06_GRAMMAR_SHA256):
            self.close()
            raise GenerationFailure("cad_worker", "grammar_contract", "worker does not expose canonical pointer/0.3")
        self.grammar_labels = tuple(hello["grammar_labels"])

    def _read(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            stderr = self.process.stderr.read() if self.process.stderr and self.process.poll() is not None else ""
            raise GenerationFailure("cad_worker", "worker_exited", stderr[-2000:] or "CAD worker closed its IPC stream")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise GenerationFailure("cad_worker", "protocol_json", line[:300]) from exc

    def request(self, operation: str, **payload: Any) -> dict[str, Any]:
        if self.process.poll() is not None or self.process.stdin is None:
            raise GenerationFailure("cad_worker", "worker_exited", "CAD worker is no longer running")
        try:
            self.process.stdin.write(json.dumps({"op": operation, **payload}, allow_nan=False) + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise GenerationFailure("cad_worker", "worker_exited", str(exc)) from exc
        response = self._read()
        if not response.get("ok"):
            self.last_summary = dict(response.get("summary", self.last_summary))
            failure = response.get("error", {})
            raise GenerationFailure(failure.get("stage", "cad_worker"),
                                    failure.get("code", "unknown"),
                                    failure.get("message", "unknown CAD worker failure"),
                                    self.last_summary)
        result = response.get("result", {})
        if "summary" in result:
            self.last_summary = dict(result["summary"])
        return result

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.request("close")
                self.process.wait(timeout=5)
            except (OSError, GenerationFailure, subprocess.TimeoutExpired):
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
        raise GenerationFailure("model", "degenerate_frame", "FRAME3 has a zero-length axis")
    x, y, predicted_z = axes / norms[:, None]
    y = y - torch.dot(x, y) * x
    y_norm = torch.linalg.vector_norm(y)
    if float(y_norm) <= 1e-12:
        raise GenerationFailure("model", "degenerate_frame", "FRAME3 x/y axes are parallel")
    y = y / y_norm
    z = torch.linalg.cross(x, y)
    z = z / torch.linalg.vector_norm(z)
    if abs(float(torch.dot(z, predicted_z))) <= 1e-12:
        raise GenerationFailure("model", "degenerate_frame", "FRAME3 axes are coplanar")
    y = torch.linalg.cross(z, x)
    return [*values[:3], *x.tolist(), *y.tolist(), *z.tolist()]


class ModelPredictorV06:
    """Uncached Qwen decoding with request-local visual and action-local CAD state."""

    def __init__(self, model, processor, grammar_labels: Sequence[str], *,
                 max_qwen_tokens: int = 8192, max_text_subtokens: int = 96):
        self.model = model.eval()
        self.grammar = {atom: index for index, atom in enumerate(grammar_labels)}
        if len(self.grammar) != 121 or canonical_digest(list(grammar_labels)) != V06_GRAMMAR_SHA256:
            raise GenerationFailure("model", "grammar_vocabulary", "model needs the ordered 121-label v0.6 grammar")
        if model.grammar_head.out_features != 121 or model.numeric_profile != "v05":
            raise GenerationFailure("model", "head_contract", "checkpoint heads are not canonical v0.6")
        self.collator = Stage2QwenCollator(processor, grammar_vocabulary=self.grammar,
                                           stage2_conditioning="multiview_vlm")
        self.tokenizer = self.collator.tokenizer
        self.device = next(model.parameters()).device
        self.max_qwen_tokens = max_qwen_tokens
        self.max_text_subtokens = max_text_subtokens
        self.visual_forward_count = 0
        self.prefix_ids: list[int] = []
        self.prefix_embeddings = None
        self.action_ids: list[int] = []
        self.action_embeddings: list[torch.Tensor] = []
        self.feedback_events: list[tuple[int, torch.Tensor]] = []
        self.record_values: list[float] = []
        self.record_type: str | None = None
        self.action_atoms: list[str] = []

    @torch.no_grad()
    def prepare(self, images: Sequence[str | Path]) -> None:
        if len(images) != 8:
            raise GenerationFailure("conditioning", "image_count", "exactly eight ordered target images are required")
        record = {"conditioning": {"text": LEGACY_ADAPTER_INSTRUCTION,
                                   "source": "expanded9k_fixed_constant"},
                  "image_paths": [str(Path(image).resolve()) for image in images]}
        try:
            (_, _, values, pixels, grid, visual, context) = self.collator._conditioning_prefix(record)
        except (OSError, TypeError, ValueError) as exc:
            raise GenerationFailure("conditioning", "images", str(exc)) from exc
        if len(values) >= self.max_qwen_tokens:
            raise GenerationFailure("conditioning", "max_qwen_tokens", "eight-view prefix reached the Qwen token bound")
        self.prefix_ids = values
        self.image_grid = grid.to(self.device)
        self.visual_positions = visual
        self.context_position = context
        before = self.model.vision_forward_count
        self.visual_features = self.model.encode_visual(pixels, self.image_grid)
        self.visual_forward_count = self.model.vision_forward_count - before
        if self.visual_forward_count != 1:
            raise GenerationFailure("conditioning", "visual_reuse", "eight views must be encoded once per request")

    @torch.no_grad()
    def start_action(self, snapshot_path: str, _summary: Mapping[str, Any]) -> None:
        if not self.prefix_ids:
            raise GenerationFailure("conditioning", "missing_images", "prepare eight target images first")
        self.state, self.brep = load_prepared_state(snapshot_path)
        # A freshly exported live snapshot is ordered by the CAD worker's
        # CandidateKeys. Reuse the exact-bank path without any teacher target.
        self.state.certified_snapshot = self.state.active_brep_state
        autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if self.device.type == "cuda" and self.model.native_bf16_autocast else nullcontext())
        with uvnet_bn_batch_stats(self.model, True), autocast:
            self.native_maps = self.model._native_maps((self.state,), [self.brep])[0]
        ids = torch.tensor(self.prefix_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        mask = torch.ones_like(ids)
        self.prefix_embeddings, _ = self.model._prepare_embeddings(
            ids, self.state, attention_mask=mask, breps=[self.brep], native_maps=self.native_maps,
            image_grid_thw=self.image_grid, visual_token_positions=self.visual_positions,
            context_position=self.context_position, visual_features=self.visual_features)
        self.action_ids = []
        self.action_embeddings = []
        self.feedback_events = []
        self.record_values = []
        self.record_type = None
        self.action_atoms = []
        self.banks: dict[str, Any] = {}

    def _all_ids(self) -> list[int]:
        return self.prefix_ids + self.action_ids

    @torch.no_grad()
    def _append_ids(self, values: Sequence[int]) -> None:
        if len(self.prefix_ids) + len(self.action_ids) + len(values) > self.max_qwen_tokens:
            raise GenerationFailure("decoder", "max_qwen_tokens", "Qwen context reached its external token bound")
        ids = torch.tensor(list(values), dtype=torch.long, device=self.device).unsqueeze(0)
        self.action_ids.extend(int(item) for item in values)
        self.action_embeddings.append(self.model.base_model.get_input_embeddings()(ids))

    def _append_atom(self, atom: str) -> None:
        self._append_ids(self.collator._encode_atom(atom))
        self.action_atoms.append(atom)

    @torch.no_grad()
    def _hidden(self) -> torch.Tensor:
        ids = torch.tensor(self._all_ids(), dtype=torch.long, device=self.device).unsqueeze(0)
        mask = torch.ones_like(ids)
        embeddings = torch.cat((self.prefix_embeddings, *self.action_embeddings), dim=1)
        if self.feedback_events:
            embeddings = embeddings.clone()
            for boundary, vector in self.feedback_events:
                if boundary < embeddings.shape[1]:
                    embeddings[:, boundary:, :] += vector.to(embeddings.dtype)
        positions = self.model._vlm_position_ids(ids, mask, self.image_grid)
        result = self.model._backbone_forward(embeddings, mask, positions).last_hidden_state
        return result[0, -1]

    @staticmethod
    def _record_for(atom: str, choices: Sequence[str], prior: Sequence[str]) -> str | None:
        if atom == "<frame>":
            return "FRAME3"
        if atom == "<plane>":
            return "PLANE3"
        if atom == "<vec>":
            return "VECTOR3"
        if atom == "<line>" and prior and prior[0] == "<st>" and "RotateTransform" in prior:
            return "AXIS3"
        if atom == "<pt>" and "<line>" in choices:
            return "POINT3"
        if atom == "<dir>" and "NONE" in choices and prior and prior[0] == "<ss>":
            return "DIRECTION3"
        return None

    @torch.no_grad()
    def grammar_atom(self, choices: Sequence[str]) -> str:
        if not choices:
            raise GenerationFailure("grammar", "no_legal_atom", "live grammar has no legal continuation")
        if any(atom not in self.grammar for atom in choices):
            raise GenerationFailure("grammar", "unknown_atom", "worker emitted an atom outside checkpoint inventory")
        if len(choices) == 1:
            chosen = choices[0]
        else:
            hidden = self._hidden().to(self.model.grammar_head.weight.dtype)
            logits = self.model.grammar_head(hidden).float()
            indices = torch.tensor([self.grammar[atom] for atom in choices], device=logits.device)
            selected = logits[indices]
            if not bool(torch.isfinite(selected).all()):
                raise GenerationFailure("model", "nonfinite_grammar", "grammar logits are not finite")
            chosen = choices[int(selected.argmax())]
        prior = tuple(self.action_atoms)
        self._append_atom(chosen)
        record_type = None if self.record_values else self._record_for(chosen, choices, prior)
        if record_type is not None:
            hidden = self._hidden().to(self.model.numeric_heads.records[record_type].weight.dtype)
            values = self.model.numeric_heads.records[record_type](hidden).float().tolist()
            if not all(math.isfinite(value) for value in values):
                raise GenerationFailure("model", "nonfinite_record", record_type)
            if record_type == "FRAME3":
                values = _project_frame3(values)
            self.record_values = values
            self.record_type = record_type
        return chosen

    def deterministic_atom(self, atom: str) -> None:
        self._append_atom(atom)

    def forced_atoms(self, atoms: Sequence[str]) -> None:
        for atom in atoms:
            self._append_atom(atom)

    @torch.no_grad()
    def pointer(self, kind: str, _role: str) -> dict[str, Any]:
        pointer_type = PointerType("PTR_" + kind)
        bank = self.banks.get(kind)
        if bank is None:
            bank = self.model.candidate_view(self.state, pointer_type, native_maps=self.native_maps)
            self.banks[kind] = bank
        if not len(bank):
            raise GenerationFailure("pointer", "empty_bank", f"{kind} has no current candidates")
        hidden = self._hidden()
        scores = self.model.query_heads.score(hidden, bank, pointer_type).float()
        if len(scores) != len(bank) or not bool(torch.isfinite(scores).all()):
            raise GenerationFailure("model", "nonfinite_pointer", kind)
        index = int(scores.argmax().item())
        key = _external_key_dict(bank.index_to_external(index), kind)
        if self.model.feedback is not None:
            boundary = len(self._all_ids())  # after the marker's final Qwen subtoken
            self.feedback_events.append((boundary, self.model.feedback_for(pointer_type, bank, index)))
        return {"index": index, "key": key}

    @torch.no_grad()
    def numeric_atom(self, kind: str) -> str:
        if self.record_values:
            value = self.record_values.pop(0)
            if not self.record_values:
                self.record_type = None
        else:
            hidden = self._hidden().to(self.model.numeric_heads.scalar.weight.dtype)
            value = float(self.model.numeric_heads.scalar(hidden).float().item())
        if not math.isfinite(value):
            raise GenerationFailure("model", "nonfinite_scalar", kind)
        if kind == "INTEGER":
            minimum = 1 if "<result_bodies>" in self.action_atoms else 0
            atom = str(max(minimum, round(value)))
        else:
            atom = format(value, ".17g")
        self._append_atom(atom)
        return atom

    @torch.no_grad()
    def text_atom(self) -> str:
        text_ids: list[int] = []
        for _ in range(self.max_text_subtokens):
            logits = text_logits(self.model, self._hidden()).float()
            if not bool(torch.isfinite(logits).all()):
                raise GenerationFailure("model", "nonfinite_text", "TEXT logits are not finite")
            token = int(logits.argmax().item())
            text_ids.append(token)
            self._append_ids((token,))
            raw = self.tokenizer.decode(text_ids, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            try:
                value = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(value, str) and value:
                self.action_atoms.append(raw)
                return raw
        raise GenerationFailure("model", "text_termination", "TEXT did not form a JSON string within its bound")


class CausalDecoderV06:
    """One action loop shared by both public inference entrypoints."""

    def __init__(self, worker: CadWorkerClient, predictor, *, max_actions: int = 64,
                 max_atoms_per_action: int = 4096):
        self.worker = worker
        self.predictor = predictor
        self.max_actions = max_actions
        self.max_atoms_per_action = max_atoms_per_action

    def run(self, images: Sequence[str | Path], output_dir: str | Path, *,
            prefix_crs: str | Path | None = None, prefix_actions: int | None = None) -> GenerationResult:
        if len(images) != 8:
            raise ValueError("both inference entrypoints require eight ordered target images")
        destination = Path(output_dir).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        actions: list[dict[str, Any]] = []
        failure = None
        exported = None
        try:
            initialized = self.worker.request("init", prefix_crs=str(Path(prefix_crs).resolve()) if prefix_crs else None,
                                              prefix_actions=prefix_actions)
            self.predictor.prepare(images)
            for _ in range(self.max_actions):
                opened = self.worker.request("begin_action")
                self.predictor.start_action(opened["snapshot"], opened["summary"])
                response = opened
                action = {"index": opened["summary"]["action_index"], "atoms": [], "pointers": []}
                actions.append(action)
                for _atom_count in range(self.max_atoms_per_action):
                    decision = response.get("decision")
                    if decision is None:
                        raise GenerationFailure("grammar", "missing_decision", "action ended without <es> or <em>")
                    category = decision["category"]
                    if category == "grammar":
                        choices = tuple(atom for atom in decision["choices"]
                                        if atom not in MARKER_TO_KIND or
                                        opened["summary"]["candidate_counts"][MARKER_TO_KIND[atom]] > 0)
                        if (not action["atoms"] and opened["summary"]["action_index"] == 0 and
                                not any(opened["summary"]["candidate_counts"].values()) and "<ss>" in choices):
                            choices = ("<ss>",)
                        atom = self.predictor.grammar_atom(choices)
                    elif category == "deterministic_id":
                        choices = decision["choices"]
                        if len(choices) != 1:
                            raise GenerationFailure("grammar", "deterministic_id", "ID allocation is ambiguous")
                        atom = choices[0]
                        self.predictor.deterministic_atom(atom)
                    elif category == "numeric":
                        atom = self.predictor.numeric_atom(decision["numeric_kind"])
                    elif category == "text":
                        atom = self.predictor.text_atom()
                    else:
                        raise GenerationFailure("grammar", "decision_type", f"unexpected {category}")
                    response = self.worker.request("advance", atom=atom)
                    action["atoms"].append(atom)
                    pending = response.get("decision")
                    if pending is not None and pending["category"] == "pointer":
                        selection = self.predictor.pointer(pending["kind"], pending["role"])
                        bound = self.worker.request("bind", kind=pending["kind"],
                                                    index=selection["index"], key=selection["key"])
                        forced = bound["forced_atoms"]
                        self.predictor.forced_atoms(forced)
                        action["atoms"].extend(forced)
                        action["pointers"].append({"position": pending["position"],
                                                   "kind": pending["kind"], "role": pending["role"],
                                                   "index": selection["index"], "key": bound["external_key"]})
                        response = bound
                    if atom == "<es>" and "<result_bodies>" not in action["atoms"]:
                        committed = self.worker.request("commit", final=False)
                        action["feature_id"] = committed["feature_id"]
                        action["body_outputs"] = committed["feature"].get("body_outputs", [])
                        break
                    if atom == "<em>":
                        committed = self.worker.request("commit", final=True)
                        action["feature_id"] = committed["feature_id"]
                        action["body_outputs"] = committed["feature"].get("body_outputs", [])
                        exported = self.worker.request("export", output_dir=str(destination), partial=False)
                        break
                else:
                    raise GenerationFailure("decoder", "max_atoms_per_action", "action reached its external atom bound")
                if exported is not None:
                    break
            else:
                raise GenerationFailure("decoder", "max_actions", "program did not predict <em> within its action bound")
        except GenerationFailure as exc:
            failure = exc.as_dict()
            try:
                exported = self.worker.request("export", output_dir=str(destination), partial=True)
            except GenerationFailure:
                exported = None
        trace_path = destination / "generation-trace.json"
        trace = {"representation": "pointer/0.3", "supervision": "0.6-causal-generative",
                 "mode": "continue_from_state" if prefix_crs else "image_to_cad",
                 "images": [str(Path(image).resolve()) for image in images],
                 "prefix_crs": str(Path(prefix_crs).resolve()) if prefix_crs else None,
                 "prefix_actions": prefix_actions, "actions": actions,
                 "last_committed_state": self.worker.last_summary,
                 "failure": failure, "export": exported}
        trace_path.write_text(json.dumps(trace, indent=2, sort_keys=True, allow_nan=False) + "\n",
                              encoding="utf-8")
        return GenerationResult(failure is None, exported.get("crs") if exported else None,
                                exported.get("step") if exported else None, str(trace_path),
                                tuple(exported.get("result_bodies", ())) if exported else (),
                                self.worker.last_summary, failure, tuple(actions))


def image_to_cad(images: Sequence[str | Path], output_dir: str | Path, *, predictor,
                 cad_python: str | Path, b3_source: str | Path,
                 max_actions: int = 64, max_atoms_per_action: int = 4096) -> GenerationResult:
    with CadWorkerClient(cad_python=cad_python, b3_source=b3_source) as worker:
        return CausalDecoderV06(worker, predictor, max_actions=max_actions,
                                max_atoms_per_action=max_atoms_per_action).run(images, output_dir)


def continue_from_state(images: Sequence[str | Path], prefix_crs: str | Path,
                        output_dir: str | Path, *, predictor, cad_python: str | Path,
                        b3_source: str | Path, prefix_actions: int | None = None,
                        max_actions: int = 64, max_atoms_per_action: int = 4096) -> GenerationResult:
    with CadWorkerClient(cad_python=cad_python, b3_source=b3_source) as worker:
        return CausalDecoderV06(worker, predictor, max_actions=max_actions,
                                max_atoms_per_action=max_atoms_per_action).run(
                                    images, output_dir, prefix_crs=prefix_crs, prefix_actions=prefix_actions)
