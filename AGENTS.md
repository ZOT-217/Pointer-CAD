# Pointer-CAD-Extended

Read PROJECT_MAP.md, CODE_READING_GUIDE.md, docs/STRICT_PCAD.md and KNOWN_ISSUES.md. The authoritative model is strict-frame PCAD v1.1: contract strict-sketch-frame-v3-angle-codebook, 96 labels, 1024 shared numeric bins, five typed banks, real selected-candidate feedback and <em> returning active bodies. No separate final-body prediction, WorldDatum bank, ResolvedGeometry bank or extra pointer mask.

The current trainer already inherits validated DDP, Batch2, idle-rank handling, BN/nonfinite recovery and checkpoint/RNG restoration. Reuse it. ../CAD-MLLM-Pipeline owns CRS, upstream pruning/prepared samples, shared low-level Native sampling and release orchestration. The current package is `src/pcad_extended`; bulk scheduling of supervision builds lives in Pipeline `cadquery2crs.production.pcad`. This repository owns PCAD admission, prefix Native/selection binding and token supervision. compile_record requires prepared cad-crs-sample-v1 records; never silently prune raw corpus input. `src/cadquery_baseline/` owns the independent CQ objective; `src/cad_evaluation/` owns offline evaluation and shared STEP scoring. Keep execution, representation, conditioning, candidates, networks, training and inference in their corresponding PCAD packages. `scripts/` contains launchers and runtime wrappers only.

Python style: use Ruff 0.14.6 (`ruff format`, 88 columns); run `ruff format --check` on edited files. In this workspace the executable is `../runtime/tools/ruff/bin/ruff`. Keep one statement per line and expand compound statements into indented blocks. Keep formatting changes separate from behavior changes.

No training, dataset rebuild, public publishing, point-cloud redesign or token-reconstruction remedy unless specifically requested. Frozen experiments and production outputs remain intact. Use focused tests; keep canonical documentation concise rather than adding historical worknotes.

Sketch cplane defines the actual frame directly; pface retains face-relative placement and signed normal offset. Do not restore redundant cplane direction/origin/rotation fields or silently load pre-v2 supervision/checkpoints.
