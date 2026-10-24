# sample-20329 First-Sketch Prefix Divergence

Source: final checkpoint step 10966; first Sketch only. The saved baseline is BF16/FlashAttention with Cache OFF.
Atom indices are zero-based. Positive margin means `<sx>` continuation beats the strongest legal exit.

| Saved free trace | First difference | GT / predicted | Type | First numeric mismatch at aligned index |
|---|---:|---|---|---|
| [pointer-v06-term-20329-baseline-20261023-image_to_cad](/mnt/afs/L202500475/outputs/pointer-v06-term-20329-baseline-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json) | 1 | `SELF_FRAME` / `XY` | grammar | 4 (after first drift) |
| [pointer-v06-term-20329-optimized-20261023-image_to_cad](/mnt/afs/L202500475/outputs/pointer-v06-term-20329-optimized-20261023-image_to_cad/samples/sample-20329/image_to_cad/generation-trace.json) | 1 | `SELF_FRAME` / `XY` | grammar | 4 (after first drift) |

The first GT mismatch is the reference-plane Grammar Atom, before FRAME3 numeric generation. Saved free-run Curve margins do not share a GT prefix after that point.

| Curves so far | Earlier GT probe | Saved Cache OFF | Saved Cache ACTION |
|---:|---:|---:|---:|
| 1 | +15.065 | +7.145 | +7.333 |
| 2 | unmeasured | +12.388 | +15.359 |
| 3 | +15.966 | +11.758 | +11.604 |
| 4 | -9.102 | +12.044 | +10.441 |

GT first Sketch: four Curves; correct prefix cuts after Curves 1/2/3 at 33/43/53 Atoms. The GT closure decision is at 63 Atoms (`<es>`).

GPU short continuations and live GT-prefix margins: **not yet run**. The user starts ACP manually. No generation or CAD commit is claimed.
