# B+ v0.6 termination and runtime

All entries below are actual supplied runs. Missing optimized results or GPU parity are unmeasured.

| Run / mode | Atoms / Lines | First Action closed / committed | New commits | Termination |
|---|---:|---|---:|---|
| pointer-v06-smoke-20329-image-32k-20261023 / image_to_cad | 2702 / 268 | False / False | 0 | timeout/sample_wall_time |
| pointer-v06-smoke-20329-continuation-32k-20261023 / continue_from_state | 2679 / 266 | False / False | 0 | timeout/sample_wall_time |

| Run / mode | Qwen forwards / computed positions | Qwen GPU s | Grammar worker s | Warm s | Peak allocated / reserved GiB |
|---|---:|---:|---:|---:|---:|
| pointer-v06-smoke-20329-image-32k-20261023 / image_to_cad | 1610 / 22103966 | 1187.380 | 496.839 | 1800.429 | 9.945 / 39.059 |
| pointer-v06-smoke-20329-continuation-32k-20261023 / continue_from_state | 1598 / 22032840 | 1184.064 | 513.518 | 1800.625 | 9.971 / 39.059 |

GPU input positions count actual newly computed positions (uncached prefixes count repeatedly). Worker time is internal parsing/binding time. Parent, host and GPU timings overlap and must not be summed.

Curve-list diagnostics are in `curve-decisions.jsonl`: each legal logit, rank, probability and the `<sx>` minus best exit margin. Existing traces without logits cannot supply these values.

- [pointer-v06-smoke-20329-image-32k-20261023 / image_to_cad](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-smoke-20329-image-32k-20261023/samples/sample-20329/image_to_cad/generation-trace.json)
- [pointer-v06-smoke-20329-continuation-32k-20261023 / continue_from_state](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-smoke-20329-continuation-32k-20261023/samples/sample-20329/continue_from_state/generation-trace.json)
