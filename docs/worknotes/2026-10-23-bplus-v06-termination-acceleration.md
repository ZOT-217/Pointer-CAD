# B+ v0.6 Termination Diagnosis and Action-Local Cache

Base: inference P1 fixes `686b629`, current parent `c878793`. Checkpoint remains `step-00010966.pt`; B3 parser and training artifacts are read-only. No ACP job was started.

## Diagnosis Evidence

The prior real Checkpoint Smoke directories are `outputs/pointer-v06-smoke-20329-image-32k-20261023` and `outputs/pointer-v06-smoke-20329-continuation-32k-20261023`. They each ran to the 1800-second request timeout. Image-to-CAD emitted 2702 Atoms and 268 Lines; continuation emitted 2679 Atoms and 266 Lines. Neither predicted `<es>`, attempted a commit, or committed an Action. There is no evidence of an EOF parse failure: the live Grammar repeatedly offered `<es>` and other exits after a completed Line, while the model chose `<sx>` again. The old traces did not save Grammar Logits, so the exact exit-vs-continue rank remains to be measured by the bounded diagnostic below.

For sample-20329, the exact v0.6 training overlay is `/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data/overlays/train/3ef96832b7639c18bd39e2af.json`. It contains 136 Grammar targets, 4 Pointer targets, and 14 Record targets. Sketch 1 is 64 Atoms, has one loop and four `<line>` curves at positions 24, 34, 44, and 54; `<es>` is supervised at position 63. Sketch 2 is 109 Atoms, has two loops with four `<line>` curves each at positions 107, 117, 127, 137 and 150, 160, 170, 180; `<es>` is supervised at position 189. These are zero-based positions in the full v0.6 command; Sketch 2 begins at position 81. No other sample was inspected.

## Implemented

- `--diagnose-sketch` records every legal Sketch Curve-type and Curve-list candidate's Grammar Logit, legal-set probability, rank, Atom position, Lines so far, and `<sx>` minus the strongest exit Logit. It adds no forward; it is restricted to at most 512 Atoms per Action.
- `--qwen-cache action` incrementally feeds newly appended Qwen positions into action-local `past_key_values`; it preserves full multimodal MRoPE positions, Native/image conditioning, generated number/TEXT context, and post-marker typed Pointer feedback. The cache resets at every Action boundary. `--qwen-cache off` preserves the reference path.
- `--grammar-runtime cached` caches B3 current/proposed parser statuses and restricts B3 candidate probes only in a recognized Sketch local-Line production. The canonical B3 parser still validates each tested candidate. `reference` retains the full 121-label oracle.
- `scripts/check_pointer_v06_cache.py` tests a prescribed short suffix over sample-20329's first two Prefix Actions. It predicts the FACE Pointer, compares Hidden/Grammar/Scalar/Record/TEXT/Pointer outputs across cached and uncached paths (including after feedback), and is explicitly not a generation-quality result.
- `scripts/analyze_pointer_v06_termination.py` combines supplied Smoke JSONL and Trace files, compares matching baseline/optimized runs, and emits a concise report and per-decision Curve Logit JSONL.

## Measured Before GPU A/B

The historical Smoke numbers are recorded in `benchmarks/pointer_v06_termination_20261023/prior-smoke-analysis/report.md`; their underlying Trace links point to the shared output directories. An offline replay of the first 384 Atoms from both real smoke traces compared every Worker Decision and Parser Status: outputs matched exactly. CPU Grammar-only time was 10.77 s versus 0.380 s (28.3x) for image-to-CAD, and 11.57 s versus 0.433 s (26.7x) for continuation. Status parses fell from 29,091 to 2,228 and candidate probes from the full inventory to 2,071. The replay did not run Qwen or OCC and is not an end-to-end latency estimate.

The CPU cached/uncached Qwen unit test passed with three-axis MRoPE positions and post-Pointer feedback: Hidden, Grammar, Scalar, Record, and Pointer-score outputs matched within `atol=2e-6`, `rtol=2e-5`; cache positions were processed once and reset between Actions. Actual GPU numeric parity, new Curve Logits, optimized generation trajectory, GPU runtime, and GPU memory remain unmeasured until the user launches the commands below.

## Targeted Validation

- PointerCAD Python: `tests/test_pointer_v06_inference.py` — 16 passed. The existing scripted CAD integration runs both entrypoints using the optimized Grammar worker.
- cadquery2crs Python: `tests/test_pointer_v06_cad_worker.py` — 23 passed, including equivalent Line candidates and cache invalidation at Pointer binding.
- PointerCAD Python: `tests/test_pointer_v06_freegen_benchmark.py` — 5 passed, 1 skipped because CadQuery is not installed in that Python environment; geometry evaluation itself is unchanged.
- Final focused MRoPE/cache-offset/Pointer/diagnostic check — 2 passed. Python compilation, shell syntax, and `git diff --check` passed.

## User-Started GPU Runs

Run these in order in the manually allocated ACP GPU job, from this worktree. Each Smoke requests only one Action with a hard 384-Atom cap and 300-second sample deadline. The baseline is expected to end as an incomplete external length limit; this is diagnostic output, never a successful CAD generation. Run baseline before optimized so the emitted Curve Logits are available for diagnosis.

```bash
bash scripts/run_pointer_v06_termination_smoke.sh baseline /mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023
bash scripts/run_pointer_v06_termination_smoke.sh parity /mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-20261023
bash scripts/run_pointer_v06_termination_smoke.sh optimized /mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023
```

The two Smoke phases use the same Checkpoint, eight images, mode, prefix CRS/prefix length, `--max-actions 1`, `--max-atoms-per-action 384`, `--max-qwen-tokens 8192`, and `--sample-timeout-seconds 300`. The cached and uncached fixed-prefix comparison is capped at 300 seconds and records explicit tensor errors and top-1 agreement.

After all three commands finish, create the combined result report:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/analyze_pointer_v06_termination.py \
  --runs \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-image_to_cad \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-continue_from_state \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-image_to_cad \
  /mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-continue_from_state \
  --cache-parity /mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-20261023/cache-parity.json \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-term-analysis-20261023
```

Expected output files are `summary.json`, `curve-decisions.jsonl`, and `report.md`. The baseline and optimized free-generation Atom streams are compared separately from the numerical cache parity check. If the optimized run still repeatedly chooses `<sx>`, the result is a generation/termination learning failure; do not raise the Atom cap or treat the partial trace as a completed model.
