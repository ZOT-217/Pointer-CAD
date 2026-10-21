# B4 pointer/0.3 unified free-running inference

Date: 2026-10-22. This isolated worktree starts from B4 canonical training
commit `97aeef6e46f340e18544267e2018457b69adfac0`. The read-only B3
runtime is `cadquery2crs-b3-v06-crs-byte-identity-20261021` at
`af58b1b62a90d5f43b9a270e358b92c6a7d41918`. No B3 grammar, training
loop, Train2K output, or A-line producer was changed.

## Implemented contract

`models/crs_pointercad/inference_v06.py` contains one action decoder for
`image_to_cad` and `continue_from_state`. It accepts no supervision record.
The persistent Python 3.11 worker in `scripts/pointer_v06_cad_worker.py` owns
live OCC state and B3 `CausalGrammarV03`. A handshake checks the ordered
121-label inventory and digest before prediction. The worker returns legal
next grammar atoms, deterministic IDs, numeric/TEXT sites, and a pointer's
generated kind and grammar role. The Python 3.9 model process scores grammar
atoms at the preceding Qwen position, ranks a typed live bank after the
marker's last subtoken, and feeds the selected embedding into subsequent
positions. It serializes predicted scalar/record/TEXT values into later
context. `RESOLVED_GEOMETRY` inline atoms come from the chosen candidate.
The first empty-state action is Sketch. The eight images are encoded once per
request; Native/Owner features refresh from the new snapshot after each
committed action. The native encoder uses CUDA BF16 autocast when configured.

Each selected model index is checked against its external CandidateKey and
the worker's current execution-local bank. The worker lowers the complete
B3 Action IR into existing CRS v0.7 fields and calls the registered CAD
executor once. It allocates immutable Body IDs from kernel outputs, retains
historical Bodies, and publishes a new Native snapshot only after success.
The action runs in a detached reconstruction context. A failed action leaves
the last committed state available for partial CRS/STEP export. The final
action predicts nonempty Body ordinals within `<result_bodies>` and
`<results_end>`; the worker checks those Bodies after execution, validates
the completed CRS, then accepts `<es><em>`. External action, atom, Qwen token,
and TEXT limits return explicit failures rather than acting as learned stops.
Continuation reconstructs the supplied CRS prefix once into the persistent
worker; later generated actions use that live state and never read future
source actions.

`scripts/infer_pointer_v06.py` loads only a trained
`pointer-v06-b4-owner-ddp-ce-v1` checkpoint with the canonical grammar digest
and `global_step >= 1`. It rebuilds the accepted B4 model and restores its
trainable tensors and saved non-backbone buffers. The original local Qwen
backbone remains the source of frozen weights. The CLI emits
`generated-crs.json`, `generated.step`, and `generation-trace.json` on
success; failures emit the last committed `partial-crs.json` and STEP when a
Body exists. Both modes use the same decoder and worker.

## Feature dispatch and existing executor limits

The generic B3 Action parser and lowerer were checked against authored cases
for every family; `REGISTRY` dispatches the resulting CRS feature. This is
software pathway coverage, not evidence that the trained model will choose
each branch correctly.

| CRS family | Live route | Existing B3 executor limit exposed as failure |
| --- | --- | --- |
| Sketch | Profiles, loops, curves, references, frame and datum | Actual B-Rep VERTEX selection has no certified pointer/0.3 bank; numerical Point3D remains expressible. |
| Extrude | Profiles, participants, start/extent branches | Through-all needs participant Bodies; through-all from entity is unsupported; twist and taper combinations are constrained (`crs/features/extrude.py`). |
| Revolve | Profiles, axis, participants, angle extents | Reconstruction requires a linear axis and supported angle extents; ToEntity/other extent definitions raise `UnsupportedFeatureVariant` (`crs/features/revolve.py`). |
| Sweep | Ordered profiles/path, orientation, transition | Invalid CAD geometry or unsupported orientation is reported by the registered handler. |
| Loft | Ordered sections and interpolation | The handler validates section-loop and interpolation restrictions. |
| Mirror | Body list, mirror frame and combine choice | The registered handler reports kernel/semantic failures. |
| Shell | Body/face selections and thickness | One owning Body version in face mode; simultaneous inside and outside thickness is unsupported (`crs/features/shell.py`). |
| Fillet | Repeated EDGE selections, radius, propagation | The registered handler reports kernel/selection failures. |
| Chamfer | Repeated EDGE or paired EDGE/FACE selections | The registered handler reports kernel/selection failures. |
| Boolean | Target/tool groups and keep-tools flags | The registered handler reports invalid partition or kernel failures. |
| Transform | Translate and rotate records, ordered Bodies | The registered handler reports invalid variant or kernel failures. |
| Split | Plane, retained-side flags and multiple output Bodies | The registered handler reports invalid plane/kernel failures. |

The worker does not silently substitute another operation when a handler
rejects a variant. The six certified pointer kinds are BODY, FACE, EDGE,
PROFILE, SKETCH_REFERENCE and RESOLVED_GEOMETRY. TEXT mode is decodable from
the existing language head, but useful TEXT generation still needs trained
examples and measurement. The B3 reference grammar reparses prefixes and is
deliberately slower than a compiled grammar FSM; this implementation favors
correct uncached decoding for the first real-checkpoint experiment.

## Focused evidence

Run from this worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/cadquery2crs/bin/python -m pytest -q tests/test_pointer_v06_cad_worker.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python -m pytest -q tests/test_pointer_v06_inference.py
```

Results: 19/19 worker tests and 6/6 B4 tests passed. The tests include
fifteen authored branch cases spanning all twelve families, B3 parse to CRS
lowering roundtrips, exact live CandidateKey ordering, empty model-side B-Rep
load, multi-body/immutable-history state updates, and a mock neural head that
checks three-subtoken typed-marker feedback position and structured numeric
output. A scripted prediction stream generated a real archived Sketch and
Revolve through CadQuery, exported STEP, and produced the same two actions
from both entrypoints. An invalid predicted final root returned the last
committed sketch without committing the Revolve. The scripted predictions
are software tests; no full Qwen checkpoint or GPU inference was run, and
they do not demonstrate learned generation quality.

## First authorized real-checkpoint run

Use a trained v0.6 checkpoint from a user-run experiment. The example points
to the planned Train2K step-800 location; set `CHECKPOINT` to the actual
completed checkpoint if that path differs. Both commands use the same real
eight-view sample, and write only under `/tmp`:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-b4-unified-v06-inference-20261022
CHECKPOINT=/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00000800.pt
SAMPLE=/mnt/aoss/zero2cad-train-20261019-A-0001/dataset/train/ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__20329__c951c0fd-5585-d9f3-2fe4-cc0e6f0f6a6e
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python scripts/infer_pointer_v06.py image_to_cad \
  --checkpoint "$CHECKPOINT" --images "$SAMPLE"/modalities/images/view_0{0..7}.png \
  --output-dir /tmp/pointer-v06-image-to-cad-20329 --max-actions 8
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python scripts/infer_pointer_v06.py continue_from_state \
  --checkpoint "$CHECKPOINT" --images "$SAMPLE"/modalities/images/view_0{0..7}.png \
  --prefix-crs "$SAMPLE"/variants/000-v000/representations/crs.json --prefix-actions 2 \
  --output-dir /tmp/pointer-v06-continue-20329 --max-actions 8
```

The first scientific readout should inspect each command's trace and final
CRS/STEP or typed failure, then compare against the fixed teacher-forced E1
report as separate evaluation modes. No ACP job or GPU run was launched here.
