# B+ v0.6 Numerical Prefix Drift Rescue

Base: `17b1eb3` (`Record sample-20329 prefix divergence GPU results`). This
prepares one controlled intervention on sample-20329's first Sketch. It uses
the final step-10966 checkpoint, GT action prefix length 53, BF16/FlashAttention
2, Qwen KV Cache OFF, greedy decoding, and the reference CAD Worker. No ACP job
was started by Codex.

## Conditions

- A reuses the prior GPU branch at
  `/mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-3.json`.
  It first differs from GT at numeric Atom 56 (`-0.04` versus
  `-0.024644171819090843`), then selects `<sx>` at the matched Curve-4 point
  with margin `+9.480874`; `<es>` is legal. It reaches the 48-Atom cap without
  closing or committing.
- B replaces every live numeric slot with its GT value while all preceding
  discrete Atoms still match the GT structure.
- C replaces only the first aligned numeric slot after the seed, expected at
  Atom 56. Later values remain model predictions.

The decoder hook is optional and defaults off. A rescue value goes through the
normal numeric serialization and `_append_atom` path. The hook records the
raw predicted value, role, GT value, both subtoken counts and IDs, and verifies
that the IDs actually appended to the context match the requested replacement.
The subsequent hidden-state Forward consumes embeddings built from those
written IDs. Numeric value differences do not themselves break structural
alignment; the first discrete mismatch or numeric-kind mismatch disables all
later GT substitutions. No future GT Grammar choice is inserted or used to
choose the model's branch.

The [experiment config](../../benchmarks/pointer_v06_numeric_rescue_20261024/config.json)
and [report/ACP command](../../benchmarks/pointer_v06_numeric_rescue_20261024/report.md)
record the full setup. The runner writes `summary.json`, `results.jsonl`, and
separate B/C traces beneath
`/mnt/afs/L202500475/outputs/pointer-v06-numeric-rescue-20329-20261024`.
The baseline numeric text is re-encoded using the same loaded tokenizer for
subtoken-length comparison; that tokenization was not captured in the earlier
baseline run.

## Preparation Validation

CPU tests cover structural alignment, stopping after a Grammar divergence,
first-scalar-only behavior despite later numeric value differences, different
prediction/replacement token lengths, and verification that the following
Forward reads the replacement-token embedding. The focused inference and
prefix-probe regression suite passed (`25 passed`). `py_compile`, CLI `--help`,
and `git diff --check` passed. The CUDA-discovery warning from running tests
with GPUs hidden is environmental; tests passed.

## GPU Status

A, B, and C have actual measurements. A reuses the earlier baseline: it diverged
numerically at Atom 56, preferred `<sx>` over legal `<es>` by `+9.481`, then
hit the 48-Atom bound without closing. The user launched the original B/C
command manually. B completed in 4.726 seconds, wrote 11 Atoms, closed the
Sketch and committed it. The raw scalar at Atom 56 first differed from GT;
the intervention replaced all four aligned numeric values (Atoms 56, 58, 60,
62), and the fourth-Curve exit margin became `-9.102`, selecting `<es>`. The
context remained aligned with GT through the exit. This supports a numeric
prefix rescue for this sample, but does not show whether the first scalar alone
is sufficient or separate numeric magnitude from changed Subtoken sequences.
It is a committed Sketch, not a complete CAD or geometry-quality result.

The process crashed after writing B because `flush=True` was accidentally
passed to `json.dumps`. The runner fix puts flushing on `print()` and adds
`--resume`; the resumed job validated B and ran C. C replaced only Atom 56,
then diverged numerically at Atom 58. At the structurally corresponding
fourth-Curve exit, `<es>` was legal but rank 3, `<sx>` won with margin
`+12.473`, and the branch hit the 48-Atom bound in 6.473 seconds without
closing or committing. Alignment was disabled at Atom 63 when the branch
wrote `<sx>` instead of GT `<es>`.

The paired intervention supports an accumulated numeric-prefix effect for
this sample: all four aligned scalar replacements restored termination, while
the first replacement alone did not. It does not show that any one of the
remaining three values is individually necessary, and it cannot separate
numeric magnitude from the changed serialized Subtoken sequence. C's exit is
structurally comparable to GT but does not have the exact GT numeric prefix.

## Recovery Validation

After the resume fix, the focused numeric-rescue and prefix-divergence CPU
suite passed (`9 passed`). The saved B Trace was loaded and checked against the
expected seed, cache/numerics/backend, intervention mode, and filename; the
CLI help and Python compilation passed. `git diff --check` is part of the
pre-commit check. The completed GPU output is under
`/mnt/afs/L202500475/outputs/pointer-v06-numeric-rescue-20329-20261024/`.

No training, representation, grammar, parser, or loss was changed.
