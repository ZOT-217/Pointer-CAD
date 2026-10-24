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

## Validation

CPU tests cover structural alignment, stopping after a Grammar divergence,
first-scalar-only behavior despite later numeric value differences, different
prediction/replacement token lengths, and verification that the following
Forward reads the replacement-token embedding. The focused inference and
prefix-probe regression suite passed (`25 passed`). `py_compile`, CLI `--help`,
and `git diff --check` passed. The CUDA-discovery warning from running tests
with GPUs hidden is environmental; tests passed.

## GPU Status

Only A has actual measurements. B/C remain pending the user's manual ACP launch.
No termination rescue or causal result is claimed before those output files
exist. No training, representation, grammar, parser, or loss was changed.
