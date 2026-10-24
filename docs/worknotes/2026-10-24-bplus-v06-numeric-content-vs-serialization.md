# B+ v0.6 Numeric Content vs Serialization

Base commit: `6f99254134986da8a219d84a7a0a707811020bb9`. This note records a fixed-prefix diagnostic for `sample-20329`, first Sketch, final checkpoint step 10966. The four conditions score one Grammar decision after Curve 4; there is no free-running generation or CAD commit.

## Controls

All conditions use the same 63-Atom prefix structure and score the decision at Atom position 63. The model input ends before the future GT `<es>`. Conditions A/B contain GT Scalars `[-0.04, 0.04, -0.04, -0.04]`; C/D contain the four numbers emitted at the corresponding positions by the saved baseline trace. A/C use `repr(float)` and B/D use `.17g`. Each short/long pair parses to identical Python floats. Serialization changes token text, count, and positions together, so it does not isolate token length alone.

The prediction values in C/D come from the actual saved baseline free-running trace at Atom 53: `[-0.024644171819090843, 0.0048008132725954056, -0.029746668413281441, -0.027281943708658218]`. The GT-vs-prediction rescue trace is not used for these values.

## CPU Preflight

The targeted tests passed (`5 passed`) and the script passed `py_compile`. A CPU preflight with the local Qwen tokenizer and B3 Parser confirmed:

| Condition | Scalar subtoken counts | 63-Atom action prefix subtokens |
|---|---|---:|
| A: GT, `repr` | 5, 4, 5, 5 | 218 |
| B: GT, `.17g` | 21, 20, 21, 21 | 282 |
| C: baseline values, `repr` | 21, 20, 20, 20 | 280 |
| D: baseline values, `.17g` | 21, 21, 21, 21 | 283 |

All four prefixes parse to the same B3 Curve-list decision with `<sx>` and `<es>` legal. The Qwen live-prefix path records the actual Scalar token IDs and checks them against the tokenizer output for every condition before accepting a score.

The GT four-Line Loop is a closed square with side length `0.08` in stored Sketch-local units. Replacing Curve 4 with the baseline prediction values creates a `0.0384029192` gap between Curve 3 and Curve 4, and a `0.0163364551` gap between Curve 4 and Curve 1; Curve 4 length is `0.0324859780`. B3 `ordered_curves` uses a `1e-9` endpoint join tolerance and rejects that hybrid Loop as disconnected. No zero-length line or nonadjacent segment crossing was found. This geometry check does not establish why the model prefers continuation.

## ACP Run

No GPU scoring has run for this diagnostic, so the four logits, margins, GPU latency, and GPU environment remain unmeasured. Run this command from the inference worktree on a manually allocated single GPU:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=15s 8m /root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_v06_numeric_serialization.py \
  --manifest benchmarks/pointer_v06_termination_learning_20261023/manifest.json \
  --baseline-trace /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-3.json \
  --gt-probe /mnt/afs/L202500475/outputs/pointer-v06-termination-gt-prefix-20261023/termination-results.jsonl \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --b3-source /mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --device cuda:0 --branch-timeout-seconds 180 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-numeric-serialization-20329-20261024
```

The runner loads the model once and performs four score-only prefixes with BF16 + FlashAttention and Qwen Cache OFF. It refuses a nonempty output directory. Expected result files are `summary.json`, `results.jsonl`, `report.md`, and four `trace-*.json` files under the output directory. The report will calculate the A/B and C/D serialization effects and the A/C and B/D content effects only after the GPU scores exist.
