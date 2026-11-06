# Endpoint and tools-only Union remediation — 2026-11-06

Scope: exactly 143 floating-point endpoint failures and 34 Union failures from completed Mixed500K shard 0. No other numeric audit corrections are included.

## Changes

- Numeric encoding absorbs at most four binary64 ULPs beyond a fixed domain endpoint. The observed endpoint failures were within this bound. All frozen numeric domains, in-domain mappings and dequantization remain unchanged. At zero the allowance is subnormal ULPs, not an absolute epsilon; real overflow remains filtered.
- Union accepts an empty target list when its tool list is nonempty, matching the existing CRS Union runtime. A completely empty Union is invalid. Cut/Intersect target requirements and singleton BODY supervision are unchanged. No new tokens.
- `compile_supervision()` extracts the existing normalization/encoding/decoding and validation path, accepting saved derived CRS, bindings and committed Native states. Normal record production calls the same helper.
- `scripts/pcad_retry_supervision.py` writes supervision and outcomes into a fresh directory, linking existing derived artifacts. It does not execute actions or sample Native. Existing CRS structural/source validation and quantized Sketch profile/wire checks still run.
- Source-index `validation` is overridden by frozen manifest `val`, matching the existing shard worker. This fixes only retry metadata handling.

The accepted pruning, WorldDatum, typed pointers, NA alignment, selected-geometry feedback and Fillet/EqualChamfer positive-set rules are preserved.

## Actual outcome

| Group | Attempted | Recovered | Still filtered |
|---|---:|---:|---:|
| Endpoint | 143 | 140 | 3 |
| Union | 34 | 33 | 1 |
| Total | 177 | 173 | 4 |

The four remaining records pass the corrected original failure but encounter a later exclusion:

- Two endpoint-group records: `unsupported_variant:Sketch.nonplanar_reference:CylinderSurface`.
- One endpoint-group record: `out_of_range:sketch_cs_origin_a:-1.0666666666666667`.
- One Union-group record: `out_of_range:sketch_cs_origin_a:-1.07`.

These remain valid derived CRS/Native artifacts without current v1.1 training supervision. No broader recovery is claimed.

Effective shard membership stays 5,447. All 5,447 derived JSON and Native records remain available. Supervision increases from 4,887 / 59,241 actions to **5,060 / 63,082 actions**, leaving 387 filtered records. Train: 4,792 / 58,248 actions; val: 88 / 1,617; test: 180 / 3,217.

## Artifacts and continuation history

Root: `/mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/`.

- Immutable baseline: `shards/000-consolidated-01/`.
- First retry: `endpoint-union-retry-01/`, 173 completed outcomes (169 recovered, four filtered). Four remaining records had partial link-only directories when the split-alias assertion interrupted the helper. That directory is preserved; it has no completion marker.
- Continuation: `endpoint-union-retry-02/`, only the four missing outcomes, all recovered. Its own effective index includes only those four replacements; use the consolidated index below for the complete result.
- Final combined results: **`endpoint-union-consolidated-01/`**. `records.jsonl` contains the 177 retry outcomes; `effective-records.jsonl` contains all 5,447 records exactly once. `train_records.jsonl`, `val_records.jsonl`, `test_records.jsonl` select eligible supervision. Matching `*_pruned_json.jsonl` and `*_native.jsonl` preserve geometry membership, including filtered records.
- Exact retry membership: `configs/pcad_extended_v1_1/endpoint_union_retry.jsonl` in this worktree.

The retry used two local CPU workers. Sum of per-record retry time: 152.66 seconds (not elapsed wall time). New Native blocks: **0**. All completed results were preserved; no completed record was retried. Consolidation only assembled metadata indexes.

## Validation and production use

26 focused tests passed (seven upstream deprecation warnings), covering all numeric endpoints, real overflow and nonfinite rejection, tools-only Union parsing/emission, empty-operation rejection, split aliases, and existing grammar/pruning/planes/feedback/datum regressions. All 177 retries used the production supervision helper against saved states. Readability evidence checks normalization equality and artifact reuse, plus representative endpoint/Union sidecars, candidate bindings and Native arrays. No GPU/model training, action replay or Native resampling was run.

Evidence is in `docs/pcad_extended_v1_1/evidence/endpoint_union/`; full local logs and the consolidation/verification scripts are under `outputs/endpoint-union/` in this worktree.

Code is isolated in `/mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union`, branch `fix/pcad-v1_1-endpoint-union`, based on `ebc4074441ba7a81921b1e73135ea2e8a3f53f0f`. The original production worktree remains clean at that base revision. Ongoing production can continue unchanged; it does not automatically acquire these fixes. Future manually launched production may use this fixed worktree, or remaining endpoint/Union failures can be retried afterward using saved artifacts. No active job, canonical source or published dataset was modified.
