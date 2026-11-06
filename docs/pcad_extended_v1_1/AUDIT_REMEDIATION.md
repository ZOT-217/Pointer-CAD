# Independent audit remediation — partial, production hold

**Update: the WorldDatum frame blocker below is resolved.** See [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md) for the current implementation and focused ACCEPT evidence. Earlier test results and limitations below remain historical.

**Current reconciliation:** see [CONTRACT_RECONCILIATION.md](CONTRACT_RECONCILIATION.md). WorldDatum normal-offset mapping remains BLOCKED. Earlier reports and compiled sidecars are historical; they do not establish acceptance of the amended grammar.

Date: 2026-11-06. This follow-up fixes the two deterministic code discrepancies identified in the independent audit of `989d56a`. It is **not** a claim of strict Design Lock acceptance. ACP jobs remain unlaunched.

## Corrected learning targets

Only `FilletFeature.input_entities.edges` and equal-distance Chamfer edges use remaining-GT positives. All other lists use a single corresponding GT positive per pointer event, preserving their existing token syntax and source order. The regression verifies both approved edge lists use 4→3→2→1 and a two-Body Transform uses 1→1. There are no inference masks or new losses.

## Corrected Sketch derivation

Pruning tracks individual needed Profiles and References in addition to feature/Body dependencies. Retaining a Sketch no longer retains all its declarations. Explicit dependencies of a selected Reference are recursively retained; dependencies of removed References are not traversed. Unused declarations are removed before ID reassignment, selection-table filtering, normalization and committed candidate reconstruction. Sketch execution still commits atomically. Per-record metadata lists removed Profile/Reference IDs. Canonical sources stay unchanged.

The focused executable fixture defines two Profiles and two References, selects the second of each, prunes the first, rekeys and successfully executes the derived Sketch+Sweep. A second fixture appends an unused Profile and Reference to real train04851 without modifying its source assets: quantized encode/decode/execute and Native compilation both pass; its committed snapshot has only one Profile and the two actually used References. [Execution evidence](evidence/audit-fix/sketch-pruning-execution.json) and [Native check](evidence/audit-fix/sketch-pruning-native.json). These are labeled fixtures, not naturally occurring corpus examples.

## Focused rerun

- [17 tests pass](evidence/audit-fix/tests.txt), including both new regressions.
- The existing 27+4 main real pilot was rerun: [22/31 retained](evidence/audit-fix/execution-report.json), 69 executed actions, all twelve families. The two previously failed supplemental probes were not unnecessarily repeated.
- Static production on those same 31 records retained [21 records/66 actions](evidence/audit-fix/production-report.json): Train 14/48, Val 5/14, Test 2/4. Filters remain unchanged: empty list 2, final live mismatch 2, numeric range 4, Shell selection 1, missing terminal STEP 1. Exact [record outcomes](evidence/audit-fix/production-filtered.jsonl) are retained.
- Only the existing 31 source examples were examined for naturally unused declarations/branches; [none had nontrivial retained pruning](evidence/audit-fix/pruning-existing-pilot.json). No new corpus search was performed.
- No new Qwen run: these changes do not change token vocabulary, candidate input shapes or pointer slots, and the retained real pilot has no declaration removals. The prior actual Qwen smoke remains evidence for the unchanged model path. A WorldDatum slot/input change will require a fresh bounded model check.

## Unresolved highest-priority document and WorldDatum semantics

The audit gives precedence to `PCAD_Extended_V1_1_Design_Lock.md` and `Codex_PCAD_Extended_V1_1_OneDay_Task.md`. Neither was present among the supplied primary-root files. Their paths have been requested. The currently copied `REPRESENTATION_SPEC.md` is the earlier supplied `PCAD_Extended_v1_1_final_design_execution.md`; its direct WorldDatum rule conflicts with the newly cited lock and is not asserted to override it.

The audit's required mechanism is clear: Sketch Plane `<pface>` must use a field-specific FACE-like pool including three datum candidates with internal `CandidateKey.kind=WORLD_DATUM`; Shell/Chamfer FACE fields must exclude those datums. The unresolved semantic point is the frame of those fixed planes after record normalization. For p′=s(p−c), source XY generally becomes z′=−s·c_z, while the CRS `validate_source(WorldDatum)` requires the canonical plane at zero. It raises `selection_source_mismatch` for a translated datum. Merely injecting fixed-origin datum keys into the normalized state silently changes the model. Using transformed datum candidates instead requires the same transform at inference and a defined CRS lowering source. Neither choice is silently introduced.

**Required clarification:** provide the two authoritative file paths, and establish whether the three fixed datums live at the normalized model origin or are transformed source datums. The current direct-constructor route remains unchanged and nonconforming to the cited lock until this is resolved. No global FACE-bank widening, new pointer type or coordinate-prediction mechanism was added.

## Terminal Native decision and sidecar spelling

Keep final Native conditioning for now. `<em>` has no pointer loss, but the current model conditions every action/End prediction on committed geometry through `context_projection`; free inference also supplies that geometry. Dropping it only for teacher-forced End would change this input contract. Current source packs expose pre-action snapshots; all 21 retained pilot records still require one missing final-owner sample from certified STEP. Missing certified STEP (one pilot record) and multiple unsampled terminal owners remain explicit asset filters. This known cost/coverage limit is not presented as fixed; no generic fallback or upstream replay was added.

The aligned placeholder remains literal `<na>`, never a vocabulary entry, prediction or Pointer target. Current compiler/model/tests agree on that literal. The audit describes it as low impact and allows contract clarification; exact `NA` spelling should be settled against the missing authoritative lock before publication. No compatibility alias was introduced.

The eight manifest files and manual commands remain prepared in the [runbook](PRODUCTION_RUNBOOK.md), under production hold. Complete the datum/spec resolution and its bounded checks before launching them.
