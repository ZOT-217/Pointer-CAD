# B+ v0.6 First-Sketch Prefix Divergence, sample-20329

Base: `9076cb7a0b9be4605f799450589b1ca8190ad573`. Scope is one sample,
the first Sketch, final checkpoint step 10966, BF16/FlashAttention 2,
**Qwen KV Cache OFF**, and the reference CAD Grammar Worker. This note records
completed CPU analysis and the pending user-started ACP command. No new GPU
measurement, training, Grammar change or long Smoke has occurred.

## Measured From Saved Traces

The [offline report](../../benchmarks/pointer_v06_prefix_divergence_20261024/report.md)
and [structured inspection](../../benchmarks/pointer_v06_prefix_divergence_20261024/offline-inspection.json)
compare the GT v0.6 Overlay against the existing [uncached image-to-CAD trace](/mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json)
and [cached trace](/mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json).
Both first diverge at **zero-based Atom 1**: GT `SELF_FRAME`, free prediction
`XY`. This is a `reference_plane` **Grammar** decision, before numerical
generation. The first different numeric at the same aligned index is Atom 4,
GT `0.0` versus uncached `0.02160649` (cached `0.02544841`), already after
the Grammar divergence. Earlier cache A/B comparison found its first
*between-run* difference at Atom 4; that is a different comparison.

| Curves in current Loop | Prior B4 GT-prefix margin | Saved Cache OFF margin | Saved Cache ACTION margin |
|---:|---:|---:|---:|
| 1 | +15.065 | +7.145 | +7.333 |
| 2 | unmeasured | +12.388 | +15.359 |
| 3 | +15.966 | +11.758 | +11.604 |
| 4, GT exit point | **-9.102** | **+12.044** | **+10.441** |

Margin is `<sx>` logit minus the strongest legal Curve-list exit. **These
saved free-run rows do not share a GT prefix after Atom 1**, and the prior
B4 GT probe uses its teacher-forced conditioning path. The table is evidence
of divergence, not an isolated causal estimate for a single Atom.

## Short GPU Probe Prepared

`scripts/probe_pointer_v06_prefix_divergence.py` replays only the past GT
first-Action Atoms through the real Worker and predictor at three seeds:
**33/43/53 Atoms**, immediately after GT Curves 1/2/3. At each seed it
greedily generates at most **48 new Atoms** or **90 seconds**, stopping on
Sketch closure, typed failure or the bound. It uses the existing eight views,
checkpoint loader, predictor Grammar/Scalar/Record/Pointer methods and Worker.
No later GT Atom or GT Pointer is supplied to generation. A fourth **63-Atom
GT terminal prefix is scored only**, never generated, to anchor the exit
margin in the *same live conditioning path*. The report matches branches by
the same Loop and Curve count and flags whether their prefixes are identical;
later matches are observational because generated values can differ.

The script writes `offline-inspection.json`, `trace-after-curve-{1,2,3,4}.json`,
`summary.json`, and a one-page `report.md` to a fresh output directory.
The three generation traces retain every predicted Atom, numeric/record
decision, legal Curve-list logits, typed Pointer, commit result and typed
failure. The Curve-4 trace is the score-only GT control.

CPU validation: the real 64-Atom GT first Sketch has cuts at 33/43/53/63;
the reference Worker accepted the first 63 GT Atoms and returned the expected
six legal Curve-list choices at every cut. The focused unit tests passed
(`3 passed`), and the CLI compiles. This checks setup, not GPU behavior.

Run **only in a manually started single-GPU ACP job** from the inference
worktree. The output directory below must be unused. The outer bound is
8 minutes; no long 384-Atom Smoke is invoked.

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=15s 8m /root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_v06_prefix_divergence.py \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --device cuda:0 --max-new-atoms 48 --branch-timeout-seconds 90 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024
```

When results exist, compare the **live GT terminal margin** with each
generated branch at the same Curve count, inspect the earliest mismatch after
each seed, and report whether `<es>` was chosen and whether the real Sketch
commit passed. Until then, short-generation completion and CAD quality are
**not measured**.
