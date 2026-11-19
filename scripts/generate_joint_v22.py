"""A GT control, B predicted numeric + fixed GT structure, C fully free new actions.
Only C claims free generation; GT prefix history is explicitly labelled.
"""

import argparse, json, time, gc
from pathlib import Path
import torch
from models.crs_pointercad.images import Stage2ImageManifest
from models.crs_pointercad.inference_v06 import (
    ModelPredictorV06,
    InferenceTelemetry,
    continue_from_state,
    image_to_cad,
    GenerationFailure,
)
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.sketch_v22 import compile_sketch_v22
from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.brep_bridge import FrozenCandidateKey
from models.crs_pointercad.selection import selection_role
from scripts.infer_pointer_v06 import (
    load_model,
    _sample_alarm,
    DEFAULT_B3,
    DEFAULT_CAD_PYTHON,
)
from scripts.validate_unified_program import Predictor


class GT(Predictor):
    sketch_version = "sketch-v2.2"


class NumericOnly(ModelPredictorV06):
    def __init__(self, *args, streams, pointers, **kwargs):
        super().__init__(*args, **kwargs)
        self.streams = streams
        self.target_pointers = pointers

    def start_action(self, snapshot, summary):
        super().start_action(snapshot, summary)
        self.stream = self.streams[summary["action_index"]]
        self.ptrs = self.target_pointers[summary["action_index"]]
        self.offset = 0
        self.pi = 0

    def grammar_atom(self, choices):
        atom = self.stream[self.offset]
        self.offset += 1
        if atom not in choices:
            raise GenerationFailure(
                "grammar",
                "predicted_numeric_structure_mismatch",
                f"GT atom {atom} incompatible with numeric prediction at {self.offset - 1}; legal={choices}",
            )
        return super().grammar_atom((atom,))

    def deterministic_atom(self, atom):
        assert self.stream[self.offset] == atom
        self.offset += 1
        return super().deterministic_atom(atom)

    def numeric_atom(self, kind, **kwargs):
        self.offset += 1
        return super().numeric_atom(kind, **kwargs)

    def text_atom(self):
        value = self.stream[self.offset]
        self.offset += 1
        self._append_atom(value)
        return value

    def forced_atoms(self, atoms, **kwargs):
        self.offset += len(atoms)
        return super().forced_atoms(atoms, **kwargs)

    @torch.no_grad()
    def pointer(self, kind, role):
        t = self.target_pointers[self.state.action_index][self.pi]
        self.pi += 1
        ptype = PointerType("PTR_" + kind)
        bank = self.banks.get(kind)
        if bank is None:
            bank = self.model.candidate_view(
                self.state, ptype, native_maps=self.native_maps
            )
            self.banks[kind] = bank
        key = FrozenCandidateKey.from_dict(t["target_candidate"])
        index = bank.external_to_index(key)
        semantic = selection_role(
            self.action_atoms[0], role, kind, self.state.action_index
        )
        mask = self.selection_state.valid_mask(bank, semantic)
        if not mask[index]:
            raise GenerationFailure(
                "pointer", "GT_control_ineligible_after_prediction", str(key)
            )
        self.selection_state.observe(bank, semantic, index, enforce=True)
        if self.model.feedback is not None:
            self.feedback_events.append(
                (len(self._all_ids()), self.model.feedback_for(ptype, bank, index))
            )
        self.decisions.append(
            dict(category="GT_pointer_control", key=t["target_candidate"], index=index)
        )
        return dict(index=index, key=t["target_candidate"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["A", "B", "C"])
    p.add_argument("--seconds", type=int, default=90)
    p.add_argument("--max-atoms", type=int, default=192)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / "results.json").exists()
    torch.set_num_threads(1)
    m, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    m.eval()
    m.language_model.gradient_checkpointing_disable()
    processor = load_processor(m.configured_base_model)
    results = []
    for job in json.load(open(a.jobs)):
        row = job["row"]
        s = compile_sketch_v22(json.load(open(row["overlay"]))["supervision"])
        tokens = s["command"]["tokens"]
        bounds = s["command"]["action_boundaries"]
        streams = {
            b["action_index"]: tuple(tokens[b["start"] : b["end"]]) for b in bounds
        }
        streams[len(bounds) - 1] = tuple(tokens[bounds[-1]["start"] :])
        pointers = {
            i: [p for p in s["pointer_targets"] if p["action_index"] == i]
            for i in streams
        }
        images = Stage2ImageManifest(row["image_manifest"]).paths_for(row["identity"])
        for mode in a.modes:
            dest = a.output / (job["label"] + "-" + mode)
            telemetry = InferenceTelemetry(torch.device("cuda:0"))
            predictor = (
                GT(streams, pointers)
                if mode == "A"
                else NumericOnly(
                    m,
                    processor,
                    labels,
                    streams=streams,
                    pointers=pointers,
                    max_qwen_tokens=8192,
                    use_cache=False,
                    telemetry=telemetry,
                )
                if mode == "B"
                else ModelPredictorV06(
                    m,
                    processor,
                    labels,
                    max_qwen_tokens=8192,
                    use_cache=False,
                    telemetry=telemetry,
                    diagnose_sketch=True,
                )
            )
            start = time.monotonic()
            try:
                with _sample_alarm(a.seconds):
                    kwargs = dict(
                        predictor=predictor,
                        cad_python=DEFAULT_CAD_PYTHON,
                        b3_source=DEFAULT_B3,
                        max_actions=job.get("max_actions", 1),
                        max_atoms_per_action=a.max_atoms,
                        grammar_runtime="sketch-v22",
                        telemetry=telemetry,
                    )
                    result = (
                        continue_from_state(
                            images,
                            row["crs"],
                            dest,
                            prefix_actions=job["action"],
                            **kwargs,
                        )
                        if job["action"]
                        else image_to_cad(images, dest, **kwargs)
                    )
                trace = json.load(open(dest / "generation-trace.json"))
                entry = dict(
                    identity=row["identity"],
                    label=job["label"],
                    mode=mode,
                    GT_prefix_actions=job["action"],
                    checkpoint=str(a.checkpoint) if mode != "A" else None,
                    checkpoint_updates=step if mode != "A" else None,
                    success=result.success,
                    termination=trace["termination_reason"],
                    failure=trace["failure"],
                    action_commits=sum(x["committed"] for x in trace["actions"]),
                    actions=[
                        dict(
                            operation=x.get("predicted_feature_type"),
                            atoms=x["atoms"],
                            committed=x["committed"],
                            pointer_count=len(x["pointers"]),
                        )
                        for x in trace["actions"]
                    ],
                    export=trace["export"],
                    trace=str(dest / "generation-trace.json"),
                    timings=trace.get("timings"),
                )
            except Exception as e:
                entry = dict(
                    identity=row["identity"],
                    label=job["label"],
                    mode=mode,
                    GT_prefix_actions=job["action"],
                    error=repr(e),
                )
            entry["seconds"] = time.monotonic() - start
            results.append(entry)
            (a.output / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(entry), flush=True)
            del predictor
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
