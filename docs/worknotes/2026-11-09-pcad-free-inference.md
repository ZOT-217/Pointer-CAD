# Strict PCAD checkpoint inference preparation

Base: `7174218902fc7977dfb7e828e8389c0379c91def`. Isolated branch
`inference/pcad-strict-rollout-20261109`. Training worktrees and remote training
code pointers are unchanged. No training objective, checkpoint or data conversion.

## Existing infrastructure reused

- `scripts/generate_image_point_2gpu.py` from Image+PC→CQ worktree/commit
  `74fcf5695e6b505dd282a9cf6b9faf7bbcc36007`: independent GPU worker processes,
  modulo-record shards, per-worker device isolation/logs, frozen inputs, resume
  and canonical-order merge. `scripts/pcad_infer_parallel.py` adapts this to any
  positive worker count and strict PCAD records. Inference has no gradient reducer
  or synchronous forward barrier. Image and Image+PC share this same entrypoint;
  the checkpoint determines whether the point branch exists.
- `backbone_qwen35.language_forward/new_hybrid_cache`: actual HF hybrid cache,
  FP32 recurrent state and separate multimodal/physical positions. Each action
  prefills its current committed geometry context once and then appends one token.
  Pointer feedback is added before appending the selected token's embedding.
  The cache resets after every executed action because geometry context changes.
- Existing PCAD parser/lowerer/CRS executor, live Native sampler and five banks.
  No GT action, pointer identity or future state enters generation. No grammar
  repair, no-repeat mask or new semantic restriction was added; greedy invalid
  syntax fails visibly. Frozen RGB/Utonia outputs are computed once per record.
- Current strict `checkpoint.load_model_state`, including Native BN buffers and
  vocabulary checking. The training checkpoint optimizer/RNG is not resumed.
  Explicit device/model/point path overrides support deployment without changing
  modality. Full local checkpoints are trusted pickle files, mmap-loaded on CPU;
  checkpoints are identified by path/size/mtime, without bulk hashing.

## Limits and export

One streaming read of the existing strict Train **index only** found:
38,265 records; maximum 734 construction actions; maximum 14,770 tokens/action;
maximum 20,350 tokens/record. Defaults are 734 actions **plus a final End opportunity**,
14,770 tokens/action and 20,992 prefix+action context. CLI overrides are explicit.
Limit exhaustion is a recorded failure, never successful truncation.

Successful rollouts save `events.jsonl`, `generated-crs.json` (model coordinates),
`normalization.json`, generated Native snapshots, `result.step`, `result.stl`,
and `result.json`. Export applies `(model / scale + center) * 1000` to convert
existing source-metre normalization back to CAD_WORLD_MM; prediction does not
receive this transform as model context. Multiple active bodies form a compound.
A later failure retains `failure.json` with generated token/Pointer trace and,
when available, `partial-result.step/.stl`. Partial bodies are never counted as
completed programs. STEP/STL can be opened directly in a CAD/mesh viewer.

Each shard flushes `generations.jsonl`, retains failures and resumes only missing
records. An incomplete JSONL tail is archived, not treated as completed. A model
load, asset I/O, CUDA/OOM or worker failure stops the invocation. Merge requires
all selected identities exactly once, preserving original cohort order and all
failures in the denominator. Full stdout/stderr is saved under `logs/`.

AFS mirror is required for AOSS-named locators. The historical `assets/aoss` name
refers to staged AFS files, not runtime AOSS I/O. No GPU is allocated by the launcher.

## Launch on a separately allocated GPU job

Set `CODE` to this inference revision's isolated directory (not training `code`).
The following example uses the first complete epoch checkpoint (31,481 updates).
Wait until the `.pt` is published; never select a `.partial` file.

```bash
BASE=/mnt/afs/260010167/cad-mllm-stageone-workspace/pcad-v11-strict-frame-20261107
EXP="$BASE/experiments/mixed500k-strict-frame-fast-20261108"
export PCAD_ENVIRONMENT=/mnt/afs/260010167/cad-mllm-stageone-workspace/final-rgb-point-unified-v11-20261106/environment.sh
export PCAD_SHARED_ASSETS="$BASE/experiments/mixed500k-strict-frame-20261108/assets"
CODE="$BASE/inference/pcad-free-rollout-20261109/code"
bash "$CODE/scripts/launch_pcad_inference.sh" \
  "$EXP/production/step-00031481.pt" \
  "$BASE/inference/epoch1-val12" \
  "$BASE/experiments/mixed500k-strict-frame-20261108/indexes/training-ready/val_records.jsonl" \
  --workers 4 --max-records 12
```

`--prepare-only` freezes a cohort without GPU/model execution. `--resume` resumes
that same output/checkpoint/settings. `--merge-only` merges finished shards.
`--keys-json` takes `[source, record_key, variant_id]` triples for a fixed selected
Val cohort; omit `--max-records` when using an explicit key list. The first 12 rows
above are an example, not a claimed representative or benchmark cohort.
For one GPU use `--workers 1`. Image-only uses its own checkpoint and output path,
with no point override. Test remains untouched until final evaluation.

Execution success is not geometry fidelity: this task exports geometry and reports
execution/valid-BRep counts; it does not invent IoU/Chamfer or claim learned rollout
quality. Current Native eval uses saved running statistics, unchanged from training
validation. Independent GPU rollout/fast-kernel validation remains necessary before
interpreting a first-epoch model's quality.

## Verification completed

- 16 targeted CPU cases passed (`tests-final.log`), including actual tiny Qwen3.5
  hybrid cached/full-forward Label logits and Pointer score comparison, selected
  feedback, action-boundary cache reset, FP32 recurrent state, missing-cache/context
  failure, current-format checkpoint loading, typed banks, actual Sketch/Extrude/End
  execution, STEP readback in source mm, partial export, uneven/idle shards,
  failure-preserving merge, and interrupted-ledger resume. Existing mocks were
  adapted to the explicit uncached reference; one stale score mock was updated to
  accept the pre-existing `normalized_candidates` argument.
- Actual pretrained Qwen3.5-2B plus step5500 LoRA/PCAD weights ran a bounded BF16
  CPU parity probe (11.3s). All three queried positions had identical Label and
  Pointer argmax. Appended hidden mean absolute differences were 0.03784/0.03915,
  value-logit max differences 0.11971/0.09818; Pointer-score max differences
  0.000235/0.002455. All 18 recurrent states remained FP32. This probe used a short
  synthetic prefix and candidate embedding; it is not a full multimodal rollout
  or GPU fast-kernel validation. No GPU was used.
- Evidence is under `/mnt/afs/L202500475/experiments/pcad-inference-20261109/`.
  The two mandatory runtime libraries (CAD kernel and model environment) import
  successfully in the current local PCAD environment. CLI and shell syntax checked.

## Execution runtime staging

Remote training successfully imports the PCAD model but its configured environment
cannot currently import `cadquery2crs`. Training consumes precomputed Native and
therefore did not require this executor. Stage only the existing clean source
package from `cadquery2crs-b3-v06-crs-byte-identity-20261021`, commit
`af58b1b62a90d5f43b9a270e358b92c6a7d41918`, into the inference directory's
`runtime/src/cadquery2crs`. `launch_pcad_inference.sh` selects that sibling runtime
after sourcing the existing environment, or accepts `PCAD_INFERENCE_CRS_SRC`.
It does not modify shared environments or the running trainer's PYTHONPATH.

The remote `--prepare-only` path already prepared 3 real Val records into four
shards without starting generation. Full remote executor import verification is
separate from cohort preparation and must pass before launch. The initial archive
extraction hit AFS ownership restrictions; repeating with `--no-same-owner` succeeded.

The full new checkpoint loader additionally loaded the actual step5500 checkpoint,
Qwen3.5-2B, Utonia-Small and all task/BN state on CPU in 10.7 seconds. Point encoder
parameters remained frozen; no model forward was run in that loading check.
