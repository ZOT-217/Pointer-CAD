# Combined CPU validation

The single release pytest invocation passed **97 unique tests, zero failures,
zero skips** in 96.71 seconds. This is the actual invocation count, not a sum of
overlapping earlier suites. One existing warning concerns converting a tensor
with `requires_grad` to a scalar in a test assertion.

```
scripts/run_unified.sh -m pytest -q \
  tests/test_token_v1.py tests/test_token_v1_numeric_repair.py \
  tests/test_token_v1_selection.py tests/test_pointer_selection.py \
  tests/test_pointer_topology.py tests/test_pointer_v06_inference.py \
  tests/test_pointer_v06_consumer.py tests/test_pointer_v06_batch2_ddp.py \
  tests/test_pointer_v05_ddp.py tests/test_unified_integration.py \
  tests/test_unified_final_evaluation.py
```

The initial combined invocation exposed an installed Transformers Qwen2.5 model
wrapper compatibility issue in a diagnostic helper. Resolving its
`language_model` decoder before accessing layers fixed the helper without
changing the Qwen3.5 backbone. The final suite above includes that regression.

| Real bounded validation | Measured result |
|---|---|
| Frozen numeric cohort | 201/201 records; 114 historical failures + 80 regression + 7 contract |
| Compilation and deterministic decode | 3,295 actions, 137,442 Value tokens, 6,525 exactly mapped Pointer targets |
| CandidateBank identity/order and compressed boundaries | All frozen records passed; same assertions run on every production record |
| Canonical seven-record compiler input | 7 records, 160 actions, 10,230 tokens; zero failures |
| Pointer train / held-out / stress | 174 / 65 / 9 completed, zero failures; max bank 20,445 |
| Existing real EDGE–FACE fixture | 18/18 legal pairs |
| Canonical TwoDistances metadata | 166/166 selected pairs covered by Native plus one bound receipt |
| Bounded completed-action execution | 12/12 operation families from original committed prefixes |
| Full Qwen3.5 CPU forward/backward | finite loss, all four trainable groups receive nonzero gradients |
| Actual Pointer mask and feedback shift | Four source CandidateKey targets legal, four next-position feedback tensors checked |
| Fresh checkpoint tensor readback | Equal saved tensors and vocabulary; zero optimizer updates |
| CPU BF16 incremental/full Qwen cache | Same Value argmax; hidden max absolute difference .25, mean .031878 |
| Actual live Native typed banks | EDGE 12, FACE 6, BODY 1, PROFILE 1; exact identity/order and finite scores |

The Qwen action is `sample-13130`, action 2, with 585 total input positions.
Gradient squared norms: Value 3238.3884, Pointer 2650.5047, GNN 106.2434,
LoRA 274.1097. These establish connectivity, not learned improvement.
Tests separately establish GNN contribution to scoring and selected feedback,
owner retention, exact-key masking, legal shared FACE reuse, boundary resets,
no forced termination, stale checkpoint/stream rejection, metric denominators,
and the separation of fixed-label predicted-prefix and free generation modes.

The operation execution receipt covers Sketch, Extrude, Chamfer, Boolean,
Revolve, Sweep, Shell, Split, Loft, Fillet, Transform and Mirror. It executes one
quantized action per family using an original committed prefix. It is **not**
complete execution of all 114 previously failed trajectories. Broad profile
validity evidence from the Numeric repair was reused; no redundant full replay.
The execution-only probe disables the old positional curve-zip diagnostic,
which cannot compare reordered loop curves reliably. The dedicated targeted
precision report uses aligned actual decoded vertices instead.

Evidence under the final experiment: `combined-validation.json`,
`logs/combined-tests-release.log`, `real-cpu-final/report.json`,
`cache-parity/report.json`, `live-banks/report.json`, `execution-final/report.json`,
`compiled-cohort.json` and `pointer/audit.json`.

The final evaluator additionally passed six focused regression tests after metric
stratum naming was finalized. Those six are already in the 97 unique-test suite
and are not added to its count. A two-action real Qwen CPU evaluation probe
verified teacher-forced retrieval, fixed-label predicted feedback, free generation
failure retention, and the checkpoint-step-0/non-learned evidence marker.
