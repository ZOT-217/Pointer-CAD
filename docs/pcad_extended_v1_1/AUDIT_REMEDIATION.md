# Independent audit remediation — ACCEPTED

**Production follow-up:** the first user-launched batch was stopped after revealing a NURBS surface control-net transform bug and unnamed nonplanar Sketch filters. The earlier READY conclusion was bounded release evidence, not full-corpus certification. See [the minimal fix and restart evidence](PRODUCTION_FIX.md). WorldDatum and the accepted v1.1 design remain unchanged.

**Historical pre-production release check (2026-11-06): READY FOR PRODUCTION.** WorldDatum frame handling at `2e40564` is accepted. Fresh test08219 production, DataLoader/Native checks and actual Qwen3.5-2B forward/backward smoke passed; see [release evidence](RELEASE_FINALIZATION.md). Previous BLOCKED/production-hold conclusions from `f3704da` and `bf46d16` are historical and superseded. No ACP job has been launched.

## Corrected learning targets

Only `FilletFeature.input_entities.edges` and equal-distance Chamfer edges use remaining-GT positives. All other lists use a single corresponding GT positive per pointer event, preserving their existing token syntax and source order. The regression verifies both approved edge lists use 4→3→2→1 and a two-Body Transform uses 1→1. There are no inference masks or new losses.

## Corrected Sketch derivation

Pruning tracks individual needed Profiles and References in addition to feature/Body dependencies. Retaining a Sketch no longer retains all its declarations. Explicit dependencies of a selected Reference are recursively retained; dependencies of removed References are not traversed. Unused declarations are removed before ID reassignment, selection-table filtering, normalization and committed candidate reconstruction. Sketch execution still commits atomically. Per-record metadata lists removed Profile/Reference IDs. Canonical sources stay unchanged.

The focused executable fixture defines two Profiles and two References, selects the second of each, prunes the first, rekeys and successfully executes the derived Sketch+Sweep. A second fixture appends an unused Profile and Reference to real train04851 without modifying its source assets: quantized encode/decode/execute and Native compilation both pass; its committed snapshot has only one Profile and the two actually used References. [Execution evidence](evidence/audit-fix/sketch-pruning-execution.json) and [Native check](evidence/audit-fix/sketch-pruning-native.json). These are labeled fixtures, not naturally occurring corpus examples.

## Historical focused rerun at f3704da

- [17 tests pass](evidence/audit-fix/tests.txt), including both new regressions.
- The existing 27+4 main real pilot was rerun: [22/31 retained](evidence/audit-fix/execution-report.json), 69 executed actions, all twelve families. The two previously failed supplemental probes were not unnecessarily repeated.
- Static production on those same 31 records retained [21 records/66 actions](evidence/audit-fix/production-report.json): Train 14/48, Val 5/14, Test 2/4. Filters remain unchanged: empty list 2, final live mismatch 2, numeric range 4, Shell selection 1, missing terminal STEP 1. Exact [record outcomes](evidence/audit-fix/production-filtered.jsonl) are retained.
- Only the existing 31 source examples were examined for naturally unused declarations/branches; [none had nontrivial retained pruning](evidence/audit-fix/pruning-existing-pilot.json). No new corpus search was performed.
- No new Qwen run: these changes do not change token vocabulary, candidate input shapes or pointer slots, and the retained real pilot has no declaration removals. The prior actual Qwen smoke remains evidence for the unchanged model path. A WorldDatum slot/input change will require a fresh bounded model check.

## Historical WorldDatum blocker — resolved

The earlier audit could not locate the renamed Design Lock and encountered the CRS fixed-origin source comparison. Those BLOCKED conclusions describe the old implementation only. The user identified `PCAD_Extended_v1_1_final_design_execution.md` as the authority and explicitly specified the source-preserving transformed datum route. The accepted adapter inverse-transforms only the datum comparison geometry before invoking the original CRS validator. Source identities, global normalization and canonical assets are unchanged. See [contract reconciliation](CONTRACT_RECONCILIATION.md) and [WorldDatum evidence](WORLD_DATUM_FRAME.md).

## Terminal Native decision and sidecar spelling

Keep final Native conditioning for now. `<em>` has no pointer loss, but the current model conditions every action/End prediction on committed geometry through `context_projection`; free inference also supplies that geometry. Dropping it only for teacher-forced End would change this input contract. Current source packs expose pre-action snapshots; all 21 retained pilot records still require one missing final-owner sample from certified STEP. Missing certified STEP (one pilot record) and multiple unsampled terminal owners remain explicit asset filters. This known cost/coverage limit is not presented as fixed; no generic fallback or upstream replay was added.

The aligned placeholder is literal `NA`, outside vocabulary, loss and feedback. This was corrected in `bf46d16`; old `<na>` sidecars are historical and must not be reused. The microfit configuration now points to freshly compiled Train data.

The eight manual 64-CPU commands in the [runbook](PRODUCTION_RUNBOOK.md) are ready for user submission. The terminal Native limitation above remains a documented record-level filter.
