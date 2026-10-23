# B+ v0.6 Termination Diagnosis and Action-Local Cache

Base: inference P1 fixes `686b629`; diagnostics/cache implementation is in commit `4dff5e7`. Checkpoint remains `step-00010966.pt`; B3 parser and training artifacts are read-only. ACP runs were started manually by the user.

## Diagnosis Evidence

The prior real Checkpoint Smoke directories are `outputs/pointer-v06-smoke-20329-image-32k-20261023` and `outputs/pointer-v06-smoke-20329-continuation-32k-20261023`. They each ran to the 1800-second request timeout. Image-to-CAD emitted 2702 Atoms and 268 Lines; continuation emitted 2679 Atoms and 266 Lines. Neither predicted `<es>`, attempted a commit, or committed an Action. There is no evidence of an EOF parse failure: the live Grammar repeatedly offered `<es>` and other exits after a completed Line, while the model chose `<sx>` again.

For sample-20329, the exact v0.6 training overlay is `/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data/overlays/train/3ef96832b7639c18bd39e2af.json`. It contains 136 Grammar targets, 4 Pointer targets, and 14 Record targets. Sketch 1 is 64 Atoms, has one loop and four `<line>` curves at positions 24, 34, 44, and 54; `<es>` is supervised at position 63. Sketch 2 is 109 Atoms, has two loops with four `<line>` curves each at positions 107, 117, 127, 137 and 150, 160, 170, 180; `<es>` is supervised at position 189. These are zero-based positions in the full v0.6 command; Sketch 2 begins at position 81. No other sample was inspected.

## Implemented

- `--diagnose-sketch` records every legal Sketch Curve-type and Curve-list candidate's Grammar Logit, legal-set probability, rank, Atom position, Lines so far, and `<sx>` minus the strongest exit Logit. It adds no forward; it is restricted to at most 512 Atoms per Action.
- `--qwen-cache action` incrementally feeds newly appended Qwen positions into action-local `past_key_values`; it preserves full multimodal MRoPE positions, Native/image conditioning, generated number/TEXT context, and post-marker typed Pointer feedback. The cache resets at every Action boundary. `--qwen-cache off` preserves the reference path.
- `--grammar-runtime cached` caches B3 current/proposed parser statuses and restricts B3 candidate probes only in a recognized Sketch local-Line production. The canonical B3 parser still validates each tested candidate. `reference` retains the full 121-label oracle.
- `scripts/check_pointer_v06_cache.py` tests a prescribed short suffix over sample-20329's first two Prefix Actions. It predicts the FACE Pointer, compares Hidden/Grammar/Scalar/Record/TEXT/Pointer outputs across cached and uncached paths (including after feedback), and is explicitly not a generation-quality result.
- `scripts/analyze_pointer_v06_termination.py` combines supplied Smoke JSONL and Trace files, compares matching baseline/optimized runs, and emits a concise report and per-decision Curve Logit JSONL.

## Measured Before GPU A/B

The historical Smoke numbers are recorded in `benchmarks/pointer_v06_termination_20261023/prior-smoke-analysis/report.md`; their underlying Trace links point to the shared output directories. An offline replay of the first 384 Atoms from both real smoke traces compared every Worker Decision and Parser Status: outputs matched exactly. CPU Grammar-only time was 10.77 s versus 0.380 s (28.3x) for image-to-CAD, and 11.57 s versus 0.433 s (26.7x) for continuation. Status parses fell from 29,091 to 2,228 and candidate probes from the full inventory to 2,071. The replay did not run Qwen or OCC and is not an end-to-end latency estimate.

The CPU cached/uncached Qwen unit test passed with three-axis MRoPE positions and post-Pointer feedback: Hidden, Grammar, Scalar, Record, and Pointer-score outputs matched within `atol=2e-6`, `rtol=2e-5`; cache positions were processed once and reset between Actions.

## Actual GPU Results Supplied by User

The baseline, cache-parity and optimized commands were run manually by the user. Their outputs are combined in `outputs/pointer-v06-term-analysis-20261023-v3/{report.md,results.jsonl,summary.json,curve-decisions.jsonl}`. All four bounded generation runs used the same `sample-20329`, checkpoint `step-00010966.pt`, 384 Atom cap and 300-second timeout. Both entrances generated exactly 384 Atoms / 36 Lines, never predicted `<es>`, and made zero Action commits. The decoder raised the expected `max_atoms_per_action` external bound; this is a genuine termination failure and not an EOF parser error. The pre-action Image-to-CAD state has no STEP. Continuation exported a valid partial STEP whose raw-coordinate OCC IoU against GT was `0.8869`; its partial output contains only the two GT Prefix Actions, so the IoU does not measure newly generated geometry.

Every measured Sketch Curve-list decision offered `<es>` legally and selected `<sx>`: 36/36 decisions in each run. The strongest exit was not competitive: the `<sx>` minus strongest-exit Logit margin had medians 7.25 / 7.12 (uncached image / continuation) and 7.25 / 7.62 (cached image / continuation). At every Curve-type decision the model selected `<line>` (36/36). This directly identifies a learned termination failure on the measured sample.

The optimized paired run reduced warm time from 45.44 to 19.77 seconds for Image-to-CAD and 51.19 to 21.14 seconds for continuation (2.30x / 2.42x for this bounded case). Qwen calls remained about 220 per run but newly computed positions fell from 600k to about 4.5k; Qwen GPU time fell from 27.1 / 27.0 seconds to 10.4 / 11.8 seconds. Cached Grammar Worker time fell from 10.44 / 11.72 seconds to 0.40 / 0.58 seconds. The measured GPU was NVIDIA H100 80GB HBM3 MIG 3g.40GB, with 7.48 GiB peak allocated and 7.67 GiB peak reserved for optimized runs. This demonstrates meaningful acceleration but does not establish exact output equivalence.

The first fixed-prefix GPU parity run failed the configured `atol=0.02, rtol=0.02` output tolerance. Grammar and Pointer top-1 selections agreed, but hidden/head tensors and Pointer scores did not all meet tolerance. Prefill outputs were exactly equal; differences first appeared after incrementally extending the cached sequence and remained after post-Pointer feedback. Rebuilding the full action cache produced zero error. That run did not capture the actual input/offset audit now added to `check_pointer_v06_cache.py`. The Flash Attention warning is emitted while Transformers constructs Qwen on CPU before the existing `.to(cuda)` call; CUDA, Vision, Qwen forward and GPU allocations all succeeded, so the warning did not prevent inference.

## Targeted Validation

- PointerCAD Python: `tests/test_pointer_v06_inference.py tests/test_pointer_v06_freegen_benchmark.py` — 22 passed, 1 skipped because CadQuery is unavailable in the PointerCAD environment. The action-local cache audit also passes on CPU for MRoPE positions, consumed embeddings, cache offsets, post-Pointer feedback and cache reset in both numeric modes.
- cadquery2crs Python: `tests/test_pointer_v06_cad_worker.py` — 23 passed in the initial implementation validation, including equivalent Line candidates and cache invalidation at Pointer binding.
- Python compilation, CLI help, shell syntax and `git diff --check` passed. GPU cache parity remains unresolved; the first GPU parity result did not record exact input and offset audits.

## User-Started GPU Runs

The generation and A/B runs are complete. To isolate the cache parity discrepancy, run one additional diagnostic in a manually allocated ACP GPU job. It uses the same checkpoint and prefix; FP32 eager attention is restricted to this fixed-prefix comparison and does not change normal inference defaults.

```bash
/root/miniconda/envs/PointerCAD/bin/python -u scripts/check_pointer_v06_cache.py \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --device cuda:0 --decoder-numerics fp32-eager --max-suffix-atoms 9 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-fp32-eager-20261023
```

Inspect `cache-parity.json`: the 9-Atom prescribed prefix includes a Typed Pointer and generated atoms after its feedback boundary. It records actual Qwen ID/embedding/MRoPE equality, cache offsets, and whether a previous causal hidden changes when the uncached prefix extends. If those inputs match and FP32 eager reaches tolerance, BF16/FlashAttention numerics explain the observed GPU drift. If it still fails, inspect the previous-hidden comparison before changing the cache implementation.

The combined report was created with:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/analyze_pointer_v06_termination.py \
  --runs \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-image_to_cad \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-continue_from_state \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-image_to_cad \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-continue_from_state \
  --cache-parity /mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-20261023/cache-parity.json \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-term-analysis-20261023-v3
```

The completed report retains all four generation traces and the fixed-prefix parity object. The 384-Atom cap remains a diagnostic bound; do not raise it or treat partial export as a completed model.
