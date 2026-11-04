# Final supervision production — vocabulary r3

The current final artifact is an ID-only remap to **1172 classes**, format `unified-cad-10bit-v1-numeric-r2-vocab-r3`. Numeric r2 semantics, all token positions and the original membership are unchanged. See FINAL_SUPERVISION_CONTRACT_AUDIT.md for measured per-split checks. The full compilation timing below is historical provenance; this cleanup did not recompile CRS. Training reads gzip record byte ranges from `packages/supervision.tar` via `compiled-locations.json`. Active CQ dependencies in the previous deployment remain untouched.

One canonical Numeric-r2 + Pointer supervision output was produced from original certified B+ supervision. Existing Sketch-v2.2 compilation supplied only the immutable eight-view conditioning prefix. No geometry, RGB, Native pack, execution binding or certificate was regenerated.

| Split | Records | Actions | Value tokens | Max action tokens |
|---|---:|---:|---:|---:|
| train | 41,285 | 500,018 | 14,700,000 | 20,175 |
| val | 768 | 13,811 | 372,343 | 1,995 |
| test | 1,536 | 27,050 | 723,565 | 5,416 |

All 43,589 records and 540,879 actions were retained. There are zero failed records, no omitted prior failures, and no truncation. Ordered record membership, identities, original split assignments, action counts, source distributions and operation distributions match the canonical indexes exactly. Every compilation checks exact Pointer coverage, CandidateKeys/order, compressed positions, action boundaries, causal snapshot step and execution ID.

| Source actions | Train | Val | Test |
|---|---:|---:|---:|
| zero2cad | 166,681 | 5,502 | 10,817 |
| cadquarry | 166,669 | 2,680 | 5,129 |
| cadevolve | 166,668 | 5,629 | 11,104 |

The longest Train action is `zero2cad100k-train/sample-54578`, action 8: **20,175 action tokens + 573 conditioning tokens = 20,748 input positions**. `max_action_tokens` is **20,992**, rounded from Train statistics. The largest Val input is 2,568 positions. Test length statistics are reported but do not set training/evaluation limits or subset membership. The historical 19,308-position result was not reused.

The 36-action frozen Val subset covers all three sources, all twelve operation families, multi-EDGE selection, TwoDistances EDGE–FACE pairs, and small/large banks including the maximum Val bank of 7,884. Its selection uses only Val metadata and deterministic hash ordering, never losses or Test.

The compiler used four workers on this CCI's measured four-CPU quota. The machine's reported 192 logical CPUs were not treated as an allocation of 192 CPUs. Approximate worker RSS was 1.6 GB including shared index pages; no ACP resources were scheduled. Train compilation took 1,574.07 seconds, Val 37.68 seconds, Test 64.06 seconds.

AFS: `/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-vocab-final-20261104`

AOSS destination: `/mnt/aoss/cad-mllm-stageone/supervision/mixed500k-v3-unified-token-vocab-final-20261104`

The compiled gzip records total **513,831,212 bytes**. Indexes, completion receipts and the exact topology sidecar accompany them. Original CRS, Native/RGB and source B+ remain immutable references. Only this one final full dataset is published.

Exact counts, action-length percentiles, longest-record identifiers, source/operation histograms and ordered-index SHA256 values are in `production-report.json`. `publication.json` records actual AOSS readback scope; `cleanup.json` records removal of superseded incomplete outputs after readback. Original Sketch-v2.2 and canonical assets are retained.

AOSS publication completed: **43,601 files**, **553,121,470 bytes** excluding three completion markers. Readback verified all split indexes/counts and compiled file sizes, 39 selected index/run/record SHA256 entries (including longest and boundary records), the production report, completion markers and all topology receipts. This is representative content verification, not an unreported full-record SHA256 sweep. The initial sequential metadata readback was resumed with eight parallel I/O workers; data was not recompiled or retransferred.
