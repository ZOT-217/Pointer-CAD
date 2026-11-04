# Combined Pointer and large-bank diagnostics

Numeric-r2 compilation and the merged selection observer were tested on the
unchanged 174 training actions, 65 held-out actions and nine independent stress
records. The full 20,445-candidate stress bank remained intact, including all
candidate keys, rows, owners and ordering. No owner filter was introduced.

| Cohort | Completed actions/records | Pointer slots | Distinct-list slots | Scripted duplicates before → after | Largest bank |
|---|---:|---:|---:|---:|---:|
| Training | 174 / 174 | 772 | 653 | 557 → 0 | 904 |
| Held out | 65 / 65 | 353 | 319 | 276 → 0 | 7,884 |
| Stress | 9 / 9 | 1,737 | 1,737 | 1,728 → 0 | 20,445 |

These are target-independent row-preference adversarial logits, not trained
Pointer scores. Each audit uses GT-prefix eligibility for target legality and
predicted-prefix history for scripted inference. All checked GT targets remained
legal; eighteen real paired selections also passed exact topology checks, with
shared FACE reuse permitted. The canonical topology audit additionally covers
all 166 selected pairs across 23 TwoDistances actions.

The real Qwen CPU forward/backward and live-bank checks establish scoring,
feedback, ownership and gradient connectivity on small actual Native states.
They do not establish Qwen accuracy on the 20,445-candidate bank. No compatible
trained final Numeric-r2 + Pointer weights were found or produced; no optimizer
experiment was run. Learned before/after Hit@1/5/10, set P/R/exact, free cardinality,
GT-prefix versus predicted-prefix degradation and within-body accuracy therefore
remain **unmeasured**, not zero or improved.

The formal Val evaluator implements these retrieval and set metrics, bank-size,
operation/source strata, within-correct-body rankings, topology coverage and
separate predicted-prefix/free-generation protocols. It does not make owner
filtering beneficial by assumption. Predicted termination remains a Label/Value
decision; the scripted cohort has fixed GT labels and cannot demonstrate free
cardinality or CAD execution success.

No Set Decoder, hierarchy, remaining-set loss, candidate permutation, new neural
head, new embedding, GNN variant or geometry-only feedback was introduced.
Evidence: `pointer/audit.json`, `combined-validation.json`, `metadata/` summaries.
