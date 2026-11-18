# Pointer-CAD-Extended

Read PROJECT_MAP.md, CODE_READING_GUIDE.md, docs/STRICT_PCAD.md and KNOWN_ISSUES.md. The authoritative model is strict-frame PCAD v1.1: 96 labels, 1024 shared numeric bins, five typed banks, real selected-candidate feedback, dependency pruning and <em> returning active bodies. No separate final-body prediction, WorldDatum bank, ResolvedGeometry bank or extra pointer mask.

The current trainer already inherits validated DDP, Batch2, idle-rank handling, BN/nonfinite recovery and checkpoint/RNG restoration. Reuse it. ../CAD-MLLM-Pipeline owns CRS/Native and release orchestration. oneshot/ and parallel_eval/ are the independent CQ comparison, not PCAD.

No training, dataset rebuild, public publishing, point-cloud redesign or token-reconstruction remedy unless specifically requested. Frozen experiments and production outputs remain intact. Use focused tests; keep canonical documentation concise rather than adding historical worknotes.
