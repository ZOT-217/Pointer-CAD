# B4 certified Pointer v0.5 VLM consumer

Implementation branch: `feature/pointer-v05-vlm-consumer`, isolated worktree
`Pointer-CAD-pointer-v05-vlm`, baseline
`7662d776cc2697ead6ae344230b0852f59f1f689`. Producer input is accepted B3
`88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27`; no producer files, frozen CRS,
Native packs or existing sidecars were changed.

## Consumer contract and call path

`train_provisional_v2_vlm.py --certified-release` dispatches to
`train_pointer_v05_vlm.py`. `CertifiedPointerV05Corpus` runs the accepted B3
reader in its Python 3.11 environment, verifies compiler source bytes and
trusted A anchors, then reads the independently versioned release in the
VLM Python 3.9 environment. No OCC execution or canonical resolver is added.
The reader checks source CRS, certificates, execution and pack identity;
the VLM reader checks every target's snapshot, ordered bank, CandidateKey,
payload array/registry row and original use-site receipt. The original
`canonical_uses`, aliases, pointer associations and declaration adaptations
remain on each certified record.

`PackedV2Record.state_for` supplies the pre-action geometry. Certified
`CandidateView` enumerates the entire saved bank in saved order, including
historical rows. It rejects legacy decoder-substate filtering. BODY uses its
causal body/Native geometry; RESOLVED_GEOMETRY contains only saved candidate
rows. Native FACE/EDGE embeddings use the existing UV-Net mapping. Target
indices are checked again against the bank actually scored by the model.

`Stage2QwenCollator` dispatches exactly `pointer/0.2` with
`0.5-causal-targets`. B1 emission descriptors determine atom locations;
the official Qwen tokenizer expands each atom to a complete subtoken span.
The frozen grammar has 115 classes. A grammar label is predicted before its
atom; pointer queries and owned record vectors use the last typed-marker
subtoken; scalar regression precedes its literal; TEXT predicts each next
subtoken of its JSON-escaped atom using the existing Qwen language head.
MODE is a grammar label and its arbitrary text is a language target.
Grammar markers retain loss even when they anchor another prediction.

`action_inputs_v05` passes image/constant conditioning and the current action
slice. The pre-action Native state is the only CAD geometry input. Later
action tokens and annotations are absent. Pointer feedback starts strictly
after its marker, and the backbone uses causal attention. The terminal
grammar atom is supervised with the last action without changing producer
boundaries. Labels, proofs and action-specific target metadata are used by
validation/losses and are not auxiliary backbone inputs.

## Numerical and declaration ownership

The shared baseline scalar head covers parameter and geometry scalar targets.
Schema record dimensions are POINT3/VECTOR3/DIRECTION3=3, AXIS3=6 endpoint
components, PLANE3=12 and FRAME3=12. These dimensions are opt-in for v0.5;
legacy AXIS3=7 and PLANE3=9 and legacy checkpoint defaults are preserved.

Each emitted numerical component has exactly one prediction owner. Only
`numeric_owner=record` creates vector regression. The other record
descriptors associate their geometry scalar targets and create no second
loss. Declarations associate existing grammar, geometry, pointer, identifier
and optional TEXT targets. Deterministic IDs and derived annotations carry
no prediction losses. Missing channels, wrong units/dimensions and duplicate
or incomplete numerical ownership fail explicitly.

The consumer keeps received source values, field/component paths and units
in metadata. It introduces no quantization or unit conversion; regression
uses the baseline float32 arithmetic. This is not a claim of float64 model
arithmetic or full-precision reconstruction of CRS fields omitted or reduced
by the frozen representation.

## Bounded evidence

The separate immutable eleven-record release is
`outputs/b4/certified-eleven`, release ID
`pointer-v05-b4-certified-eleven`. Admission/readback logs and all model
invocation stdout/stderr, metrics and exit records live under `outputs/b4/`
on shared AFS. No ACP allocation was used.

The machine-checkable `docs/audits/2026-10-14-pointer-v05-b4-consumer/coverage.json`
records 115 actions across all twelve operation families: 4,187 grammar,
702 pointer, 78 parameter scalar, 1,335 geometry scalar and 477 independently
owned record components (1,890 numerical components total). There are 42
owned vectors, 337 association-only record descriptors, eleven declarations,
eleven deterministic IDs and 563 derived annotations. All 575 original
SelectionUses are retained. These eleven real overlays contain zero alias
rows; alias normalization is exercised by the unchanged B3 constructed
tests, not claimed as real alias coverage.

Pointer counts are BODY=54, EDGE=526, FACE=7, PROFILE=103,
RESOLVED_GEOMETRY=1 and SKETCH_REFERENCE=11. Owned records are FRAME3=38,
PLANE3=1 and VECTOR3=3. `bank-order-audit.json` shows legacy construction
differed from saved rows in 75 BODY and 100 RESOLVED_GEOMETRY snapshots.

All eleven records have eight actual upstream 256x256 RGB PNG views. The
certified image index binds CQ bytes and frozen-manifest identity; the
provider rechecks actual Arrow CQ bytes and decodes all eight ordered views.
The official processor creates pixels/grids and 648 visual tokens, with the
state context outside the image modality mask. `model-positions.json` shows
all 115 actual action-input lengths and representative target maps; the
longest input is 13,117 model tokens. No fallback images were substituted.

Real Qwen causality checks mutate future/current target tokens or pointer
feedback with the legitimate prefix fixed. Prefix token IDs, MRoPE positions,
hidden queries and pointer logits stay equal within declared tolerances.
Constructed variable TEXT additionally exercises real Qwen next-subtoken
logits/loss and language-LoRA gradients. CPU fixtures cover optional
declarations, local/world NURBS data, full planes, Mirror FRAME3 and Rotate
axis endpoints; these are not all present in the eleven real records.

Initial GPU attempts are retained: `h100` was terminated before optimizer
work to correct checkpoint metadata, `h100-verified` exhausted memory on the
long Sketch, `h100-checkpointed` exhausted memory on the 4,765-face causal
snapshot and `h100-offloaded` exhausted the container's 64 GiB host memory
limit at the largest snapshot. `h100-recompute` preserved host memory, but
UV-Net's edge-to-face attention allocated a dense weights matrix during
backward that its caller discarded. `h100-efficient` then ran out of GPU
memory during backward on the same large Native graph. The runtime is a
40 GiB H100 MIG partition.
The bounded runner now enables non-reentrant activation recomputation for the
language and UV-Net forward paths. The certified UV-Net path requests only the
output of its existing attention layer, avoiding the unused dense weights.
The certified runner also executes UV-Net in bf16 autocast, using the same
dtype as its existing Qwen backbone; a real six-face/twelve-edge Native
snapshot produced finite UV-Net forward and backward gradients under this
mode. These options keep complete tokens/banks and the same model parameters.
UV-Net is not chunked, so BatchNorm batches remain unchanged; recomputation
restores its running buffers afterward. Focused tests compare predictions,
gradients and buffers with recomputation and weights-free attention enabled
and disabled. Legacy defaults retain the original behavior.

The first bf16 real-model optimizer step consumed 58 actions from seven
records. Its measured peak allocated GPU memory was 23.40 GiB. Language LoRA,
grammar, scalar/record, typed pointer, feedback, context, semantic candidate
encoder and UV-Net surface/curve front-end gradients were nonzero. The
existing UV-Net graph encoder, output fuse and curve/surface decoders had no
gradient: the baseline pointer path takes the returned `crv_pointer` and
`srf_pointer` outputs and discards the later `crv_feat`/`srf_feat` outputs.
This is an existing model-path property, not a v0.5 target drop; the B4
consumer does not change which UV-Net output feeds the pointer banks.

The resumed invocation restored model parameters and buffers, optimizer,
scheduler, Python/CPU/CUDA RNG and streaming position **exactly** at cursor 58.
Its second optimizer step consumed the remaining 57 actions from five records
(one record straddled the two blocks), reached cursor 115 and saved
`outputs/b4/h100-bf16/step-00000002.pt`. Both invocations exited normally.
Across eleven distinct image-paired records and all 115 distinct actions,
the actual model consumed 4,187 grammar, 702 pointer, 78 parameter scalar,
1,335 geometry scalar and 477 owned record components. The total of 1,890
numerical components agrees exactly with the B3 release; 337 association-only
record descriptors, eleven declarations, eleven deterministic IDs and 563
derived annotations added no independent numerical loss. Every action loss,
channel loss and backward gradient was finite. The model verified each of the
702 pointer targets against its certified pre-action bank before scoring.

The two steps had 35,919,517 trainable parameters, with 21 active gradient
groups in each step. Step one and step two had 18,227,317 and 25,010,843
nonzero gradient elements respectively. Peak GPU allocation was 23.40 GiB
and 7.92 GiB. The same four existing UV-Net tail groups had no gradient in
either step, as described above. This is a consumer engineering smoke, not a
learning claim: initial pointer top-one was 47/702 and grammar accuracy was
35/4,187. Numerical MAE by type and original unit, loss-channel means,
per-operation counts, image consumption, actual Qwen causality checks and
checkpoint receipts are in
`docs/audits/2026-10-14-pointer-v05-b4-consumer/real-model-results.json`.

Focused tests ended with 75 VLM tests passing and six existing skips. B1/B2
and legacy producer regressions passed 437 tests; B3 real-artifact regressions
passed 40. The logs and exit records remain under `outputs/b4/final-tests/`.

## Explicit limits and next task

VERTEX has no existing prediction head and is rejected. The eleven admitted
records use all six supported pointer kinds. No real TEXT, INTEGER numeric
targets, AXIS3, POINT3 or DIRECTION3 owned records occur in this release;
fixture coverage is reported separately. This consumer performs no CAD
execution and makes no executor/fidelity or free-running generation claim.

The conditional 32-record recipe is
`config/pointer_v05_micro_overfit_32.sh`; the separately owned B3 request is
`2026-10-14-pointer-v05-b4-b3-handoff.md`. No 32-record experiment has run.
Engineering correctness is judged by admission/alignment, complete loss
accounting, causal model inputs, finite backward/active gradients and exact
checkpoint state restoration. Learning is judged later by channel loss
reduction, pointer/grammar accuracy and numerical MAE by type/unit.
The B4 training consumer meets the engineering gate on the eleven-record
release. A 32-record experiment remains conditional on separate B3 admission,
verified images and explicit run authorization; it has not started.

For debugging, begin with `native_v05.verify_pointer_state`,
`sequence._collate_v05`, `training_v05.training_action_loss_v05` and
`check_pointer_v05_causality.check_model_causality`. A concrete trace is
sample-00212: action 2 is the long Sketch and action 4 is Chamfer with 444
EDGE slots; both use their own saved pre-action Native states and complete
subtoken spans. Check `coverage.json`, `model-positions.json` and the per-action
metrics before diagnosing a model-learning failure.
