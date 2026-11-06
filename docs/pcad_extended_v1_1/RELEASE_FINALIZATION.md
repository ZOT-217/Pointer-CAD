# Historical v1.1 release finalization — before first production batch

**Production follow-up:** the first user-launched batch was stopped after revealing a NURBS surface control-net transform bug and unnamed nonplanar Sketch filters. The earlier READY conclusion was bounded release evidence, not full-corpus certification. See [the minimal fix and restart evidence](PRODUCTION_FIX.md). WorldDatum and the accepted v1.1 design remain unchanged.

Date: 2026-11-06. Accepted implementation base: `2e4056490f710a02cc99193e5bf584d3183a5644`. WorldDatum is **ACCEPTED**. Earlier BLOCKED conclusions are historical. This release adds no representation, normalization, candidate, validator or Native sampling changes.

## Fresh producer and data checks

`producer.compile_record()` succeeded on real **test08219** in fresh isolated `outputs/pcad_extended_v1_1/release-final-01/test08219`: 2 actions, 43 tokens (32/10/1 including End), maximum bank size 3. The existing terminal Native path sampled one final owner from certified STEP; no existing owner blocks needed transformation. [Producer result](evidence/release-final/test08219-producer.json).

Global center `[0, -3.469446951953614e-18, 0.004]`, scale `44.44444444444444`. The Sketch selects `WORLD_DATUM/XY`, with normalized origin z = `-0.17777777777777778`. All XY/YZ/XZ candidate geometries equal the record-transformed datums and inverse-transform within CRS tolerance `1e-9`. The source-preserving adapter remains unchanged. Full real encode→decode→execute evidence from the accepted implementation remains in [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md); this finalization does not replay OCC.

An actual PyTorch DataLoader iterated Sketch, Extrude and End snapshots. All pointer keys bind to the field-specific bank; parser events equal supervision targets; every non-pointer sidecar entry is exact `NA`. All Native arrays are finite, and all bank entries resolve to finite 128D GeometryEncoder embeddings. End loads its terminal owner and produces 27 geometry embeddings. [Readability/normalization evidence](evidence/release-final/data-check.json), [reproducible checker](evidence/release-final/verify_data.py).

To avoid historical sidecars or Test leakage in microfit, the existing **Train train04851** was also freshly compiled: 2 actions, 57 tokens, one terminal owner sample. Its three DataLoader snapshots pass the same checks. [Producer result](evidence/release-final/train04851-producer.json). No corpus scan or full pilot was run. Original membership is preserved: test08219 remains Test; train04851 remains Train.

## Actual Qwen3.5-2B smoke

One invocation on local **H100 MIG 3g.40gb**, using `configs/pcad_extended_v1_1/release_smoke.json` and exclusively the new test08219 data, ran two forward/backward passes:

| Action | Total loss | Pointer loss | Label/Value grad norm | Pointer grad norm | Feedback grad norm |
|---|---:|---:|---:|---:|---:|
| Sketch (WORLD_DATUM/XY) | 10.050667 | 1.437985 | 36.204273 | 55.506828 | 0.881451 |
| Extrude (PROFILE) | 10.075822 | 1.153247 | 51.226086 | 68.137001 | 0.407276 |

Both losses and all three gradients are finite and nonzero. **Zero optimizer updates**; no checkpoint training, DDP or learned rollout. [Metrics](evidence/release-final/qwen-metrics.jsonl), [complete console](evidence/release-final/qwen-console.txt). Full original stdout/stderr remains at `outputs/pcad_extended_v1_1/release-final-01/qwen-smoke/console.log`.

The trainer permits non-Train data only under explicit `--smoke`, which already disables optimizer updates and checkpoint saving. Normal microfit still requires Train. `microfit.json` now uses only fresh `release-final-01/train04851`, independently of full production. Neither current config refers to historical `compiled-01` data.

**25 focused tests passed**; accepted audit, field isolation, feedback and WorldDatum tests remain intact. Seven upstream pyparsing deprecation warnings; no failures. [Test output](evidence/release-final/tests.txt).

## Bounded reproduction

Run from the v1.1 worktree. The producer refuses existing record destinations; use a fresh root and point copied configs to it for another check.

```bash
scripts/run_pcad.sh - <<'PY'
import json
from pathlib import Path
from pcad_extended.producer import compile_record
rows = [json.loads(line) for line in Path('configs/pcad_extended_v1_1/pilot.jsonl').read_text().splitlines()]
root = Path('outputs/pcad_extended_v1_1/release-reproduce')
for index, name in [(4, 'test08219'), (18, 'train04851')]:
    print(name, compile_record(rows[index], root / name))
PY
scripts/run_pcad.sh --model docs/pcad_extended_v1_1/evidence/release-final/verify_data.py \
  outputs/pcad_extended_v1_1/release-reproduce/test08219 \
  outputs/pcad_extended_v1_1/release-reproduce/train04851
```

The actual successful smoke command was:

```bash
scripts/run_pcad.sh --model -m scripts.pcad_train \
  --config configs/pcad_extended_v1_1/release_smoke.json \
  --output outputs/pcad_extended_v1_1/release-final-01/qwen-smoke --smoke
```

The recorded output already exists and must not be reused for a rerun. Logs were redirected to that directory's `console.log`.

## Production decision and limits

**READY FOR PRODUCTION** means the eight existing CPU shard jobs are ready for manual user submission. Exact commands, 64-CPU settings and isolated destinations are in the [runbook](PRODUCTION_RUNBOOK.md). No ACP job, full corpus scan, AOSS publication, full pilot or optimizer training was launched. Current terminal Native missing/multiple-owner filters and lack of naturally nontrivial real pruning coverage remain documented limitations; bounded retention is not a forecast for Mixed500K.

The finalization file list is [CHANGED_FILES.txt](CHANGED_FILES.txt); verify it with `git show --name-only --format= HEAD`.
