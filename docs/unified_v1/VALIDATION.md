# Formal Validation

Run `scripts/evaluate_unified_v1.py` on compatible saved final-format checkpoints.
It evaluates canonical Val only (768 records / 13,811 actions). Test is rejected
by split metadata and is excluded from subset selection and model selection.
The evaluator does not alter parameters, optimizer, DDP, or the CE objective.

```
scripts/run_unified.sh scripts/evaluate_unified_v1.py \
  --config configs/unified_v1/validation.json \
  --checkpoint /path/to/production/step-00000500.pt \
  --output /path/to/validation/step-00000500 --device cuda:0
```

Use the already allocated training machine, between training/resume invocations;
no additional GPU allocation is required. Evaluate each saved 500-update
checkpoint selected for validation, and the final checkpoint. Resume with the
unchanged four-rank trainer afterwards. Results are independent JSON reports and
per-action JSONL. An explicit `--limit-actions` is a bounded infrastructure probe,
never a full Validation result.

The report separates three protocols:

- `teacher_forced`: full Val Value CE/accuracy and GT-prefix Pointer CE/Hit@1/5/10,
  stratified by Native bank size, operation and source. Conditional set metrics
  use predictions under GT Pointer history; FACE legality is conditional on the
  GT EDGE in this protocol. Correct-body retrieval
  restricts only the metric ranking; it does not change model eligibility.
- `predicted_pointer_prefix_fixed_labels`: on the frozen 36-action subset, actual
  causal predicted entity feedback and legal masks with GT Label/Value tokens.
  This diagnostic has GT list termination/cardinality and must not be described
  as free generation. It reports retrieval and set metrics.
- `free_label_value`: the same subset, unmasked Label/Value argmax, model-predicted
  list termination and Pointer history. No GT labels, future targets or GT count
  enter generation. The fixed token budget is a rejection limit, not truncation.

Set precision/recall are micro averages over exact CandidateKeys, exact sets are
macro averages over unioned GT/predicted list scopes, duplicates use predicted
selection counts, and missing/extra lists remain in denominators. Failed or
budget-exhausted generations retain their emitted trace and never count as exact
sets. Cardinality is reported for the observed output and failures separately;
a partial trace is not a completed list. Pair validity counts independently
certified emitted FACE choices over emitted paired EDGE attempts. A missing
adjacency is an explicit failure, never a widened bank. FACE reuse is legal.
Offline subset evaluation uses published Native adjacency and bound receipts;
a predicted loose EDGE lacking either is reported as missing adjacency. Live
CAD inference can resolve exact committed-prefix incidence on demand.

Failures, skipped oversized actions, missing adjacency and metric denominators
remain visible; nonempty teacher-forced failures make the process exit nonzero.
CAD execution success is `null`: syntax, topology and gradients do not imply
execution. Bounded source execution has its own integration receipt. Free CAD
execution can be measured using `infer_unified_v1.py` after learned weights exist.

No compatible learned Numeric-r2 + Pointer checkpoint was available during
integration. Fresh step-0 CPU probes validate infrastructure only.

## Integration verification

The final frozen subset contains 36 Val actions and covers all twelve operation
families, all three sources, small/large banks, multi-EDGE lists and the Val
TwoDistances example. The maximum Val CandidateBank is 7,884 and is included.
Training's measured maximum is 20,748 input positions; its guard is 20,992.
Test metadata does not set these limits or select subset actions.

An actual fresh-step-0 CPU evaluator probe ran the first two canonical Val actions:
2/2 teacher-forced forwards and 2/2 fixed-label predicted-prefix generations
completed. Both free generations failed (one empty predicted typed bank, one
64-token infrastructure budget exhaustion); both emitted traces were retained.
No optimizer update occurred, and these outputs are explicitly marked as
non-learned infrastructure evidence. Full 13,811-action learned Validation has
not been run. Metric aggregation and generation-mode tests also pass.
