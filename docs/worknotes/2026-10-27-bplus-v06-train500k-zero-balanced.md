# Zero2CAD coverage-balanced Train500K — 2026-10-27

Recommendation: **ADOPT BALANCED ZERO2CAD500K** under the revised Zero2CAD-only scope. This is not a mixed-source experiment. CadQuarry restoration and canonical rendering remain with the user; no migration, rendering, GPU smoke, evaluation or training was launched.

## Pool and accounting

| Metric | Eligible | Previous frozen | New frozen |
| --- | --- | --- | --- |
| Complete records | 69209 | 22850 | 25496 |
| Unique supervised Actions | 1517936 | 500015 | 500003 |
| Zero2CAD share (records / Actions) | 100% / 100% | 100% / 100% | 100% / 100% |
| CadQuarry selected records / Actions | Not eligible in this revised task | 0 / 0 | 0 / 0 |
| Typed Pointer targets | 2971528 | 970987 | 1155179 |
| Advanced-operation records | 64798 (93.6%) | 21405 (93.7%) | 24548 (96.3%) |

The new selection overlaps 8,452 previous training records. Source UUIDs are unique. Original E1, fixed Internal Dev512, official Validation/Test and legacy exclusions are preserved. There is no claim of geometric design-family disjointness.

The CadQuarry production index contains 87,117 certified B+ records with Native references, but bulk canonical eight-view images were not produced. Only an eight-record B4 smoke publication exists (six train, two held out). Certification of supervision alone is not training readiness. No larger CadQuarry eligibility or Action count is claimed here.

## Operations

| Operation | Eligible Actions | Old Actions | New Actions | Change | Action coverage | Eligible records | Old records | New records | Record coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MirrorFeature | 841 | 297 | 841 | +183.2% | 100.0% | 693 | 251 | 693 | 100.0% |
| SplitFeature | 855 | 277 | 855 | +208.7% | 100.0% | 821 | 265 | 821 | 100.0% |
| LoftFeature | 2198 | 662 | 2198 | +232.0% | 100.0% | 1482 | 483 | 1482 | 100.0% |
| SweepFeature | 2506 | 816 | 2506 | +207.1% | 100.0% | 2198 | 711 | 2198 | 100.0% |
| ShellFeature | 10755 | 3530 | 9137 | +158.8% | 85.0% | 10578 | 3465 | 8960 | 84.7% |
| FilletFeature | 28346 | 9382 | 15545 | +65.7% | 54.8% | 25148 | 8315 | 12579 | 50.0% |
| ChamferFeature | 55531 | 18388 | 18835 | +2.4% | 33.9% | 51490 | 17031 | 17352 | 33.7% |
| TransformFeature | 124747 | 40829 | 33135 | -18.8% | 26.6% | 24332 | 8005 | 6767 | 27.8% |
| ExtrudeFeature | 245867 | 81025 | 81874 | +1.0% | 33.3% | 66803 | 22078 | 23748 | 35.5% |
| RevolveFeature | 253466 | 83712 | 79658 | -4.8% | 31.4% | 53625 | 17673 | 17360 | 32.4% |
| BooleanFeature | 283856 | 93328 | 84392 | -9.6% | 29.7% | 63404 | 20919 | 21222 | 33.5% |
| Sketch | 508968 | 167769 | 171027 | +1.9% | 33.6% | 69209 | 22850 | 25496 | 36.8% |

Sweep, Loft, Mirror and Split reach 100% of eligible Actions and records. Their absolute availability (2,506 / 2,198 / 841 / 855 Actions) remains the limiting factor. Shell reaches 85.0% of eligible Actions. No category was artificially equalized.

## Typed Pointers

| Type | Eligible targets | Old targets | New targets | Change | Target coverage | Eligible records | Old records | New records | Record coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RESOLVED_GEOMETRY | 14605 | 4908 | 13100 | +166.9% | 89.7% | 5175 | 1693 | 3945 | 76.2% |
| FACE | 71872 | 23990 | 35229 | +46.8% | 49.0% | 36072 | 11968 | 14881 | 41.3% |
| SKETCH_REFERENCE | 256591 | 84749 | 82783 | -2.3% | 32.3% | 54132 | 17827 | 17867 | 33.0% |
| PROFILE | 594439 | 196202 | 222285 | +13.3% | 37.4% | 69209 | 22850 | 25496 | 36.8% |
| EDGE | 899407 | 296142 | 395126 | +33.4% | 43.9% | 63903 | 21124 | 23711 | 37.1% |
| BODY | 1134614 | 364996 | 406656 | +11.4% | 35.8% | 67342 | 22247 | 24541 | 36.4% |

FACE and RESOLVED_GEOMETRY improve substantially; BODY, EDGE and PROFILE remain broad. SKETCH_REFERENCE decreases slightly, and must be watched during evaluation. Non-GT candidates were not reclassified or filtered.

## History length and runtime cost

| Actions / record | Eligible records / Actions | Old records / Actions (budget share) | New records / Actions (budget share) |
| --- | --- | --- | --- |
| 1–8 | 8530 / 48815 | 2810 / 16025 (3.2%) | 5761 / 34881 (7.0%) |
| 9–24 | 41158 / 659206 | 13587 / 217923 (43.6%) | 14084 / 211780 (42.4%) |
| 25–64 | 17563 / 613573 | 5823 / 203599 (40.7%) | 4703 / 158586 (31.7%) |
| 65–128 | 1650 / 139005 | 540 / 45313 (9.1%) | 729 / 60787 (12.2%) |
| >128 | 308 / 57337 | 90 / 17155 (3.4%) | 219 / 33969 (6.8%) |

| Per-record summary (P50 / P90 / P99 / max) | Eligible | Old | New |
| --- | --- | --- | --- |
| Actions | 18 / 38 / 97 / 803 | 18 / 38 / 95 / 629 | 15 / 35 / 120 / 429 |
| Maximum Native entities | 271 / 907 / 5748 / 28906 | 271 / 907 / 5748 / 28906 | 260 / 864 / 6635 / 28525 |
| Maximum typed candidate bank | 86 / 362 / 2139 / 20707 | 87 / 360 / 2153 / 20707 | 84 / 366 / 2189 / 18174 |
| Maximum Sketch command atoms | 80 / 152 / 1076 / 40166 | 80 / 154 / 1076 / 37102 | 82 / 198 / 1340 / 40166 |

Eligible Native summaries cover only 22,850 cached records; old and new selected Native summaries cover every selected record. Sketch atom counts are a complexity proxy, not curve/profile counts. No all-geometry feature pass was performed.

| Cheap per-record guard indicator | Old | New |
| --- | --- | --- |
| Native maximum >1024 | 1904 (8.3%) | 1993 (7.8%) |
| Action atom maximum >2304 | 79 (0.3%) | 133 (0.5%) |
| Overlay JSON bytes | 29192768089 | 32948470472 |

These are conservative per-record indicators, not measured Action fallback rates. Atom counts are not tokenizer lengths. The existing sequential Batch2 fallback stays enabled. Increased Pointer and Sketch content adds JSON/memory cost; retain the prior four-H100-80GB and ~1 TiB host-RAM planning assumption until actual startup/smoke measurements.

Extreme selected records (reported, not globally filtered):

| Indicator | Record | Value |
| --- | --- | --- |
| Longest history | ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__14439__9986cf01-e305-ba39-e574-370d2be06da2 | 429 |
| Largest action atoms | ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__76115__c72edba9-4064-c053-9555-2b0169c85b97 | 40166 |
| Largest Native maximum | ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__57003__969a999d-f6cc-e0e9-aab5-52f552ccea02 | 28525 |
| Largest typed bank | ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__50012__152ee377-0cfe-d829-a801-19e225396fa0 | 18174 |

Long plus very-long histories consume 19.0% of the new Action budget (old: 12.5%). Histories above 300 Actions: 2 records / 746 Actions / 0.1% of the new budget. Overlay bytes increase +12.9%.

## Diversity and limitations

| Coarse count-profile statistic | Eligible | Old | New |
| --- | --- | --- | --- |
| Distinct profiles | 52410 | 19242 | 20186 |
| Largest profile records | 624 | 199 | 140 |

Profiles are operation-count and Pointer-count signatures, not exact templates or geometric families. The largest selected profile is 0.5% of records; there is no evidence from these lightweight statistics of a dominant repeated profile. Global geometric deduplication was intentionally not performed. All sources are independent UUIDs, but geometric near-duplicates remain unmeasured.

Multi-entity selection is unavailable from comparable cached metadata. Multiple targets at distinct token positions can form one selection; a same-token collision count in the draft inventory is invalid for this purpose and is explicitly ignored. No claim of zero multi-entity selections is made. Source operation-family annotations and upstream num_faces are preserved in source-feature-annotations.jsonl; these are not generator/design-family identities.

| Upstream operation-family annotation (records; overlapping) | Eligible | Old | New |
| --- | --- | --- | --- |
| boolean | 44562 | 14731 | 13125 |
| chamfer | 51544 | 17057 | 17381 |
| fillet | 25442 | 8412 | 12640 |
| loft | 1486 | 484 | 1483 |
| revolve | 11112 | 3652 | 3389 |
| shell | 10617 | 3481 | 8980 |
| sweep | 2227 | 722 | 2208 |

| Upstream num_faces (P50 / P90 / P99 / max) | Eligible | Old | New |
| --- | --- | --- | --- |
| Annotation only; not Native entities | 26 / 67 / 203 / 1736 | 26 / 67 / 206 / 1221 | 27 / 74 / 250 / 1736 |

| Record-level joint exposure (not necessarily same Action) | Eligible | Old | New |
| --- | --- | --- | --- |
| SweepFeature × FACE | 1131 | 371 | 1131 |
| SweepFeature × RESOLVED_GEOMETRY | 364 | 118 | 364 |
| SweepFeature × 65+ Actions | 13 | 5 | 13 |
| LoftFeature × FACE | 468 | 155 | 468 |
| LoftFeature × RESOLVED_GEOMETRY | 222 | 63 | 222 |
| LoftFeature × 65+ Actions | 56 | 18 | 56 |
| ShellFeature × FACE | 5741 | 1914 | 5268 |
| ShellFeature × RESOLVED_GEOMETRY | 513 | 160 | 510 |
| ShellFeature × 65+ Actions | 281 | 91 | 263 |
| FilletFeature × FACE | 13739 | 4520 | 7595 |
| FilletFeature × RESOLVED_GEOMETRY | 1959 | 652 | 1815 |
| FilletFeature × 65+ Actions | 497 | 153 | 360 |

## Selection and reproducibility

Fixed seed: `zero-balanced-20261027-v1`. Lazy greedy selection maximizes concave incremental feature utility divided by Actions^0.8, with an extra cost above 128 Actions. Pool-derived rare-operation bands receive higher weights; FACE and RESOLVED_GEOMETRY, history bins, operation × rare-Pointer / history combinations, coarse operation/Pointer profiles, complex Sketch and larger candidate banks contribute diminishing returns. Full weights and scales plus ordered selected identities are frozen in selection-plan.json. No nesting, solver, hyperparameter search or action truncation. Source-diversity terms are constant in this one-source revision.

Inventory SHA256: `bd66f6b99ec761d1c67120e10533e0c5eda1c3f5fcf30387d5d190ce71feab82`. Selection SHA256: `4b2bab1f496ee7183bea154a6cc2ad93df5a7b9180d617afa3bc789fe5e6ee26`. Reproduce with `python -m scripts.prepare_pointer_v06_zero_balanced --workers 6`, then `python -m scripts.prepare_pointer_v06_zero_balanced_launch`, `CUDA_VISIBLE_DEVICES='' python -m scripts.check_pointer_v06_zero_balanced --cpu-sample --report /mnt/afs/L202500475/experiments/pointer-v06-bplus-train500k-zero-balanced-20261027/validation/compatibility.json`, and `python -m scripts.report_pointer_v06_zero_balanced`. Use the existing PointerCAD Python environment. Existing frozen outputs must match byte-for-byte.

Measured validation: manifest counts, held-out/source UUID exclusions and all frozen input hashes passed. A deterministic rerun inspected zero new overlays/Native metadata and reproduced the frozen selection exactly. The real B4 CPU corpus/collator passed on 4 selected records / 26 Actions / 32 canonical images; 17 saved Native states passed candidate-order checks. Python syntax and three shell launch scripts passed syntax checks. No model weights were loaded. Compatibility receipt SHA256: `fc65d6f3df22b1c2796bcecb74160821ef18572a79d40a57d35da55f7dcf61c9`.

## Training configuration and handoff

Fresh original Qwen2.5-VL-3B, two epochs, global16 Actions, guarded local Batch2. 500,003 Actions yield 31,251 updates/epoch and 62,502 total cosine-scheduler updates; final block has 3 Actions. The existing NCCL smoke scheduler horizon happens to match exactly, so no runtime code changed. Fixed Internal Dev512 remains the checkpoint-selection metric; E1 is comparison only. CadQuarry smoke held-out records could later be a small source-specific diagnostic after a genuine mixed-source revision.

Experiment: `/mnt/afs/L202500475/experiments/pointer-v06-bplus-train500k-zero-balanced-20261027`. Configuration: `config/pointer_v06_zero_balanced.json`. CPU receipt: `validation/compatibility.json`. No GPU or training run was performed. CPU receipt records actual selected canonical image paths and saved Native state/candidate checks.

Prepared manual commands (do not run until the intended allocation is available):
```bash
bash config/pointer_v06_zero_balanced_nccl_smoke.sh
bash config/pointer_v06_zero_balanced_ddp4.sh
# Primary checkpoint comparison at both epoch ends:
bash config/pointer_v06_zero_balanced_evaluate.sh dev512 31251
bash config/pointer_v06_zero_balanced_evaluate.sh dev512 62502
# Comparison/diagnostic commands:
bash config/pointer_v06_zero_balanced_evaluate.sh e1 62502
bash config/pointer_v06_zero_balanced_evaluate.sh termination 62502
bash config/pointer_v06_zero_balanced_evaluate.sh freegen 62502
```

Adoption tradeoff: much better scarce-operation and rare-Pointer coverage at the same Action budget. Common operations still retain tens of thousands of examples, but Transform and Boolean decrease; very-long histories and JSON volume increase. This is a coverage choice, not a demonstrated model-quality gain. Keep the previous frozen experiment for comparison. Mixed-source adoption remains deferred until CadQuarry images are ready.
