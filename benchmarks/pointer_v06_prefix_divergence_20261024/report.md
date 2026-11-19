# sample-20329 First-Sketch Prefix Divergence

This is the completed GPU probe for the final checkpoint
(`/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt`),
sample-20329's first Sketch, BF16/FlashAttention 2, Qwen KV Cache OFF, and the
reference Grammar Worker. Probe code: `3910f87b848ca9014b2febd0d05aae231cd3d563`.
GPU: NVIDIA H100 80GB HBM3 MIG 3g.40gb; Torch 2.4.1+cu124, CUDA 12.4. Only
the past GT prefix was forced; generation was greedy and capped at 48 Atoms per
branch. Atom indices are zero-based. Positive margin means `<sx>` continuation
beats the strongest legal Curve-list exit.

## Result

| Seed after Curve | GT prefix | First suffix divergence | Curve-list behavior | Closed / committed | Stop |
|---:|---:|---|---|---|---|
| 1 | 33 | Atom 36: `0.04` -> `0.03267091` (`start_point.x`) | 5/5 `<sx>` | No / No | `max_new_atoms` |
| 2 | 43 | Atom 46: `0.04` -> `0.00590101` (`start_point.x`) | 5/5 `<sx>` | No / No | `max_new_atoms` |
| 3 | 53 | Atom 56: `-0.04` -> `-0.02464417` (`start_point.x`) | 5/5 `<sx>` | No / No | `max_new_atoms` |

All three branches completed without a typed failure or timeout. Their first
new numeric slot was the first mismatch after the imposed seed. The generated
grammar immediately before each mismatch still matched GT (`<sx> <line> <lv>`).
The fourth branch was a score-only control at the complete 63-Atom GT prefix;
it selected `<es>` with rank 1, legal probability `0.9944195`, and margin
`-9.101707`. It was not a generation or CAD commit.

## Continue/Exit Margins

The same live predictor/Worker path gives the following matched observations.
The seed row is identical by construction; later rows share Loop and Curve
count but contain generated numeric prefixes.

| Seed | After Curve | GT margin | Generated margin | GT / generated top-1 |
|---:|---:|---:|---:|---|
| 1 | 1 | +15.065 | +15.065 | `<sx>` / `<sx>` |
| 1 | 2 | +13.988 | +12.496 | `<sx>` / `<sx>` |
| 1 | 3 | +15.966 | +10.295 | `<sx>` / `<sx>` |
| 1 | 4 | -9.102 | **+9.586** | `<es>` / **`<sx>`** |
| 2 | 3 | +15.966 | +11.672 | `<sx>` / `<sx>` |
| 2 | 4 | -9.102 | **+9.998** | `<es>` / **`<sx>`** |
| 3 | 4 | -9.102 | **+9.481** | `<es>` / **`<sx>`** |

The GT live margins at 33/53/63 Atoms agree with the prior teacher-forced
probe to about `1e-6`. At the fourth Curve, every generated branch reverses the
decision by roughly 18.6-19.1 logit points, while exit candidates remain
legal. This is a prediction change, not a Grammar dead end.

## Interpretation and Trace Links

The saved unrestricted traces first diverge at zero-based Atom 1 (`SELF_FRAME`
GT versus `XY`), a `reference_plane` Grammar decision. The forced-prefix probe
shows that this early error is not necessary for the terminal failure: even
after three fully correct GT Curves, the next generated Curve's numeric values
drift, and the following exit decision changes from a strong `<es>` to a strong
`<sx>`. The result supports local numeric prefix drift/exposure sensitivity;
it does not prove that one scalar alone causes the reversal or that all Sketches
have the same behavior.

No complete CRS/STEP or valid CAD geometry was produced, so no IoU or geometry
quality claim is made. Model/processor load took `31.965 s`; branch wall times
were `6.340 s`, `4.580 s`, and `5.064 s` respectively.

- [Structured summary](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/summary.json)
- [Seed 1 trace](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-1.json)
- [Seed 2 trace](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-2.json)
- [Seed 3 trace](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-3.json)
- [63-Atom GT score-only control](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-4.json)
- [Prior uncached free trace](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-term-20329-baseline-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json)
- [Prior cached free trace](/mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-term-20329-optimized-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json)
