# PCAD Extended v1.1 implementation report

**Update: the WorldDatum frame blocker below is resolved.** See [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md) for the current implementation and focused ACCEPT evidence. Earlier test results and limitations below remain historical.

**Current reconciliation:** see [CONTRACT_RECONCILIATION.md](CONTRACT_RECONCILIATION.md). WorldDatum normal-offset mapping remains BLOCKED. Earlier reports and compiled sidecars are historical; they do not establish acceptance of the amended grammar.

**2026-11-06 audit status: not a lock-compliant production release.** See [audit remediation and unresolved WorldDatum convention](AUDIT_REMEDIATION.md). Do not launch the eight ACP jobs until that issue is resolved and the changed route is verified. The original evidence below remains historical.

The implementation follows the copied [final design](REPRESENTATION_SPEC.md) and [task](TASK.md). The requested task filename `PCAD_V1__task.md` was absent; the populated source was `PCAD_V1_!_task.md`. Code and evidence are delivered in one local v1.1 commit, based on `6771e7c`, in `feature/pcad-extended-v1_1`. Exact changed files are available through `git show --stat HEAD`.

The backbone is **Qwen3.5-2B**, loaded from `/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B`. There is one Label/Value head (96 grammar labels + 1024 numeric bins) and one shared 128D Pointer head. Typed `<pedge>/<pface>/<pbody>/<pprof>/<pref>` dispatch banks. `<cplane>/<caxis>` are direct constructors; `<cref>` declares independent vector substeps within Sketch and commits atomically; degrees use `<deg1>`…`<deg7>`. `<na>` exists only in the equal-length sidecar. Generic `<pe>`, `<pd>`, `<ref>` and terminal `<res>` are absent from the active vocabulary. See [grammar](OPERATION_GRAMMAR.md), [numeric domains](NUMERIC_AND_NORMALIZATION.md), and [reuse map](PIPELINE_REUSE.md).

Pointer loss is candidate-average stable sigmoid contrastive loss, summed over events with lambda=1. Cosine scores use the existing log-temperature initialization log(1/0.07), capped at scale 100. The real four-edge equal Chamfer uses positive-set sizes **4,3,2,1**, feeding the next source GT candidate at every step. Real Sweep path events and a kernel-executed two-pair TwoDistance Chamfer regression use singleton positives. Training and free inference feed actual selected candidate embeddings. There are no repeat/incidence masks, extra heads, equivalent-candidate mining or auxiliary losses.

## Bounded results

| Cohort | Records attempted | Complete quantized execution retained |
|---|---:|---:|
| Initial real pilot (including Shell supplement) | 27 | 18 |
| Real Mirror + three Face-plane supplements | 4 | 4 |
| Additional Face-plane and Mirror probes | 2 | 0 |
| All unmodified real execution attempts | **33** | **22 (69 actions)** |

The 22 successful records cover **all twelve operation families**. The two additional failures selected missing FACE/EDGE identities after earlier quantized geometry changed. Detailed outcomes, final roots and per-operation execution evidence are in [execution.json](evidence/execution.json). Real examples expose all five pointer types, direct planes, multiple `<cref>` declarations, typed Face planes and unordered/ordered targets in [typed-examples.json](evidence/typed-examples.json). Degree 1–7 and paired Chamfer are bounded constructed kernel regressions, not claimed as seven naturally occurring degree examples.

Static Native/supervision production on the main 31 real records retained **21 records / 66 actions**: Train 14/48, Val 5/14, Test 2/4. All twelve families remain represented. This differs from execution retention because production uses certified states plus static/Sketch validation rather than full replay. The [merged report](evidence/production-report.json) includes source/operation retention, lengths and throughput. Ten record filters: empty required lists (2), final live Body mismatch (2), numeric range overflow (4), invalid Shell selection (1), missing certified final STEP (1). One overflow is the strict endpoint value 1.0000000000000002; no clipping was added. Exact reasons are [recorded](evidence/production-filtered.jsonl).

Maximum candidate bank: 76. Action token quantiles min/median/p90/p95/p99/max: 1/10/47/57/69/93 (includes `<em>`). Record quantiles: 46/69/99/107/107/126. Existing Native blocks transformed: 18; final owners necessarily sampled: 21. Native worker time: 18.3784 s, measured 2.1221 blocks/worker-second; summed local shard wall time 11.7525 s. These short local measurements are not ACP throughput forecasts.

The [Native frame check](evidence/native-frame.json) compares 12 valid face samples to decoded geometry: maximum distance 0.00103663969962 normalized units, final live Body equals the derived result. The [live bridge](evidence/live-bridge.json) executed a real Sketch+Sweep with committed candidate counts 0→3→30 and finite 128D embeddings for every candidate. It used fixed real tokens, not learned free generation.

## Result pruning

Backward closure starts from explicit source `result_bodies`, follows Body output predecessors and explicit input dependencies, retains producer Sketches and preserves action order. Whole Sketch declarations remain atomic. IDs are deterministically reassigned, bindings remapped and unrelated owners removed from each prefix. Partial retained multi-output actions are rejected with `pruning:unsafe_partial_outputs:<operation>`; a noncombining Mirror that leaves an extra original live Body is rejected with `pruning:final_live_body_mismatch`. `<em>` returns the executed live set without pointer supervision.

**Coverage limitation:** bounded source searches found no naturally occurring non-noop pruning example. All retained unmodified real samples prune zero actions. To exercise deletion without broad corpus replay, an explicitly labeled [fixture](evidence/pruning-fixture.json) appends a disconnected copy to a real two-action record. It removes two of four actions and passes [full execution](evidence/pruning-execution.json) and [Native production](evidence/pruning-production.jsonl), reusing original retained-prefix assets. It is excluded from real corpus counts. Unit tests additionally check earlier-branch removal/rekeying, unchanged sources, prefix filtering, unsafe Split output pruning and Mirror mismatch. A natural non-noop real-record example remains unverified.

## Actual Qwen check and prepared jobs

Two actual Qwen3.5-2B forward/backward passes ran on local **H100 MIG 3g.40gb** (40GB allocation, not a whole H100 80GB). Chamfer loss 12.01299, Pointer loss 2.39675, Pointer-head gradient norm 38.60069, feedback gradient norm 2.88719. Sweep loss 12.18789, Pointer loss 4.24461, corresponding norms 101.73577 and 6.96867. Label/Value gradients were also nonzero. No optimizer update occurred. [Metrics](evidence/qwen-metrics.jsonl) and the [complete console log](evidence/qwen-console.txt) are retained. These results verify the new trainable paths, not convergence or free-rollout success.

**15 focused tests passed**, including reference invisibility until Sketch commit and rejection of same-Sketch future-reference selection; [test output](evidence/tests.txt).

Eight 64-CPU job manifests reuse the existing balanced complete-record partition without another corpus partition scan. Their action loads are 67,611 / 67,611 / 67,611 / 67,609 / 67,609 / 67,609 / 67,609 / 67,610. Baselines remain Train 41,285 records/500,018 actions, Val 768/13,811, Test 1,536/27,050. The [runbook](PRODUCTION_RUNBOOK.md) provides eight manual ACP commands, merge/publish commands and the local 100-step single-device microfit command. The microfit uses two already compiled training records and does not depend on full production.

No core operation family is blocked. Remaining practical limits are the explicitly reported quantized topology/range filters, missing/multiple unsampled final assets, and absent natural non-noop pruning coverage. Full Mixed500K production, AOSS publication, optimizer micro-overfit and learned free rollout have **not** run.
