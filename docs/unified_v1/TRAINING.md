# Final training contract

Use the authoritative [RUNBOOK](RUNBOOK.md) for exact remote launch/resume commands and immutable shared-asset dependencies. Current vocabulary:1172; format `unified-cad-10bit-v1-numeric-r2-vocab-r3`. Old 1190-class checkpoints and streams are incompatible. Always start from verified Qwen3.5-2B step-0 with fresh Value Head/Embedding.

`configs/unified_v1/production.json`, `smoke.json` and `validation.json` point to the new independent remote release. Four-GPU DDP/global batch16 and optimizer settings are unchanged. Train guard20992 uses the unchanged measured maximum20748 including conditioning. No action is truncated. The one manual smoke includes the longest action, 2051-pole NURBS and topology receipt case. Production starts separately from fresh step-0 after reviewing that smoke.

Local indexed tar reads preserve one-record caching and avoid full tar extraction or training-time AOSS reads. The read-only original asset map continues to bind Native/RGB/B+ data. This release must not clean up any current Image-to-CQ dependency.

The evaluator retains canonical Val and frozen36-action generation subset. No Test tuning. CPU evidence establishes load/forward/backward/selection mechanics only, not learned accuracy or GPU memory capacity. No GPU/ACP job was launched by vocabulary cleanup.
