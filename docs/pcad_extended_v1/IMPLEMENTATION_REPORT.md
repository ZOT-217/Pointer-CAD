# PCAD Extended v1 implementation report

Implementation is in the independent `Pointer-CAD-pcad-extended-v1` worktree, branch `feature/pcad-extended-v1`, based on `c0641eeee813bcafee3930adaea22005d7843b21`. The user's original specification text and handoff are preserved; specification §12 records the subsequent user-requested `<na>` pointer-lane amendment. The final implementation revision is the commit containing this report (`git log -1`).

## Backbone and model

Confirmed backbone: **Qwen3.5-2B**, local path `/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B`, architecture `Qwen3_5ForConditionalGeneration`, hidden size 2048, 24 text layers, original visual encoder and eight-image conditioning prefix retained. The CAD model has one Label/Value head and one shared 128D Pointer head. It uses 1024 shared bins, actual selected-candidate feedback and the existing LoRA configuration. Body pooling uses full Face/GNN vectors. Loop pooling retains outer/inner information through a nonlinear projection before pooling.

No old text codec, old checkpoint migration, geometry-reference bank, snapping, incidence/no-repeat mask, numeric role head or auxiliary ranking/effect loss was added.

## Completed checks

| Check | Observed result |
|---|---|
| Final real-record encode → parse → bind → OCC execute | 25 records, 19 retained, all 12 operation families |
| New Native/supervision production and merge | 27 records, 19 retained, 57 retained actions, all 12 families |
| Retained split counts in this intentionally small pilot | Train 12/39 actions; Val 5/14; Test 2/4 |
| Retained sources in this pilot | Zero2CAD 17; CADEvolve 2; this pilot does not measure CadQuarry retention |
| Quantized geometry vs transformed existing Native | Prism: 24 valid points, maximum nearest-face distance 0.0002443793; Revolve: 12 points, 0.0010366397, normalized units |
| Explicit historical terminal result | Both historical Body 1 and Body 2 selected and bound successfully |
| TwoDistances Chamfer | Kernel fixture executes two EDGE/FACE pairs; parser slots are EDGE, FACE, EDGE, FACE |
| Direct NURBS | Degrees 1–7 decoded and committed as direct SketchReferences; invalid weight/knot tests reject |
| Live execution → Native → geometry embeddings | Four real fixed-token actions, candidate counts 3/4/23/42/77; all live candidates receive finite 128D vectors |
| Focused tests | Eight tests passed in the model environment, including actual-candidate feedback and absence of a repeat mask |
| Qwen multimodal smoke | Real local H100 MIG 3g.40gb, two final forward/backward passes, zero optimizer steps |

Final Qwen smoke: Mirror loss 9.832695; Terminal total loss 12.492827, pointer CE 1.399038, Pointer-head gradient norm 19.801838, selected-feedback gradient norm 1.662943. Earlier Sketch/Profile smoke also exercised direct-plane Sketch and PROFILE feedback. The final selected record's supervision is identical to the earlier model-smoke record after switching to current Native execution bindings.

The fixed-token live bridge and teacher-forced reconstruction are **not** learned free-generation evidence. Micro-overfit convergence, learned rollout success and production training have not been measured. The local 100-step single-device micro-overfit configuration is ready and independent of full production.

## Filtering and production limits

The final Native pilot filtered eight records: two required-list failures; four out-of-range records (including one floating endpoint just above 1); one Shell source/geometry mismatch; and one missing certified terminal STEP. Exact per-record reasons and bounded execution failures are in `evidence/`.

The frozen grammar includes ToEntity extents and FromEntity starts, but the actual CRS runtime does not execute these variants: lowering explicitly rejects them. Other explicit filters include periodic/invalid NURBS, invalid quantized loops/frames, unsupported reference roles/projection modes, direct unregistered Sweep paths, negative-normal 2D elliptical arcs, and unsupported fixed/default fields. No fallback codec or geometry repair is used.

Existing Native packs contain pre-action states. A missing single terminal result Body is sampled from its certified STEP; archived records can use the certificate's exact source-reference STEP when available on primary AFS. Multiple unsampled terminal Bodies or absent certified STEP assets filter the record. Two archived CADEvolve examples were retained using available certified assets, but full-source asset retention is unknown until production.

Production performs static CRS semantic checks and necessary Sketch/NURBS construction checks; it does not replay the whole corpus. Its retention count therefore differs from bounded OCC execution retention. This is intentional reuse of certified source states, with quantization fidelity measured separately on the pilot.

Pilot maxima: 104 candidates in a bank, 94 tokens per action/terminal, 131 tokens per complete record. Seventeen existing Native blocks were transformed and 19 terminal owners sampled. Native worker time was 15.9168 seconds, about 2.2618 blocks per worker-second; two short shard wall times summed to 11.3609 seconds. These local small-record measurements are not a production throughput forecast.

## Ready artifacts

- Exact specification: `REPRESENTATION_SPEC.md`; executable productions and defaults: `OPERATION_GRAMMAR.md`.
- Numeric domains, inverse mappings and Native transforms: `NUMERIC_AND_NORMALIZATION.md`.
- Direct implementation: `pcad_extended/{grammar,numeric,geometry,encoder,runtime,normalization,native,producer,model,inference}.py`.
- Source and component mapping: `PIPELINE_REUSE.md`.
- Real token sequence and bindings: `REAL_SEQUENCE.md`, `evidence/token-example.json`.
- Eight deterministic complete-record CPU manifests: `configs/pcad_extended_v1/shards/`; source baseline 43,589 records / 540,879 actions.
- Manual ACP, merge/publication and local micro-overfit commands: `PRODUCTION_RUNBOOK.md`.
- Micro-overfit config: `configs/pcad_extended_v1/microfit.json`.

All development and bounded work stayed on the primary CCI/AFS. Canonical assets were read only; images and point clouds were not regenerated. ACP jobs, AOSS publication, production training and remote work were not launched. Full local logs and outputs remain under `outputs/pcad_extended_v1/`; compact evidence is committed with these documents.

## Subsequent user-requested alignment change

`pointer_values` now aligns one-to-one with `value_ids`: selected CandidateKey at `<pe>`, `<na>` elsewhere. Training and free-generation interfaces use this lane; no new vocabulary class, loss, head or candidate was added. The local microfit record was compiled again into a separate output directory. Focused test results are in `evidence/na-tests.txt`; original pilot evidence above predates this storage-interface change.
