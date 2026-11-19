"""GT full multi-Action program, real v2 worker/Executor/STEP; no learned-quality claim."""

import gzip, json
from pathlib import Path
from dataclasses import asdict
from tests.test_pointer_v06_inference import ScriptedPredictor, FIXTURE, CAD_PYTHON, B3
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.inference_v06 import image_to_cad


class Predictor(ScriptedPredictor):
    sketch_version = "sketch-v2.1"

    def numeric_atom(self, kind, **kwargs):
        return super().numeric_atom(kind)

    def forced_atoms(self, atoms, **kwargs):
        return super().forced_atoms(atoms)


if __name__ == "__main__":
    s = compile_sketch_v2(json.loads(gzip.decompress(FIXTURE.read_bytes())))
    tokens = s["command"]["tokens"]
    bounds = s["command"]["action_boundaries"]
    streams = {b["action_index"]: tuple(tokens[b["start"] : b["end"]]) for b in bounds}
    streams[len(bounds) - 1] = tuple(tokens[bounds[-1]["start"] :])
    pointers = {
        i: [p for p in s["pointer_targets"] if p["action_index"] == i] for i in streams
    }
    root = Path("outputs/integration/geometry/full-program")
    root.mkdir(parents=True, exist_ok=True)
    result = image_to_cad(
        ["GT-diagnostic"] * 8,
        root,
        predictor=Predictor(streams, pointers),
        cad_python=CAD_PYTHON,
        b3_source=B3,
        max_actions=len(bounds) + 1,
        grammar_runtime="sketch-v2",
        max_atoms_per_action=8192,
    )
    receipt = dict(
        scope="complete real 17-Action GT fixture; scripted neural decisions",
        success=result.success,
        failure=result.failure,
        actions=len(result.actions),
        state=result.last_committed_state,
        crs=result.crs_path,
        step=result.step_path,
    )
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))
    assert result.success, result.failure
