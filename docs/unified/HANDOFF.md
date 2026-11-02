# Next session

Use the delivered immutable `initialization/step0.pt` (`pre500k-a8843bcf99455af68fb9d8cb`), not any smoke checkpoint. Every arm restores trainables and BatchNorm/numeric buffers and constructs a fresh optimizer. The model path/revision and initialization creation commit are in metadata; final code commit is in `commits.txt`.

Recommended sequence:

1. Acquire one already-certified real TwoDistances EDGE-FACE action with existing Native/image assets. The bounded Pointer cohort has none; avoid an indiscriminate data scan. Exercise paired GPU scoring/feedback without changing repeated-FACE or pair ordering semantics.
2. Resolve NURBS role targets from train-only actual knots/weights/counts, following `NURBS.md`. Primary configuration intentionally fails on unresolved required roles. Diagnostic overrides are not production calibration. Keep full-prefix numeric reference.
3. Run the prepared Pointer priority allocation only after choosing the one shared 350-update schedule: .1 graph feedback, .01 graph feedback, .1 raw feedback, OFF. The supplied default uses 200 total updates; all-eight alternative uses 344. Do not run both allocations as if independent budgets. Compare held-out ranking/set behavior and full historical banks, not training loss.
4. Once Mixed500K-v3 is published and roles/config frozen, use the existing DDP trainer with the unified initialization. Validate one resource-appropriate action before manual ACP submission. H100 MIG 40GB validation does not certify RTX5090 memory headroom.
5. A separate final L4/L5 job should rebind all Pointer sites, recompute maps and downstream positions exactly once, preserving identities/splits/Native/B-Rep. No L0–L3 regeneration, OCC replay or second full data copy is authorized by this integration handoff.

Implementation interfaces:

- `models/crs_pointercad/unified.py`: `validate_config`, `create_model`, `attach_contract`, `factory`.
- `numeric_v2.py`: `ResidualNumericEncoder`, `NumericTargetConfig`, `source_role`, `record_roles`. SI at all external boundaries; target and feedback scales are separate.
- `training_v05.py`: production scalar/record T1 loss and SI diagnostics; remapped online Pointer specs.
- `model.py`: GNN row map, full candidate scoring reuse and `feedback_for`; selected feedback mode is explicit.
- `backbone_qwen35.py`: single loader/checkpoint schema, all task/LoRA/buffer state.
- `sketch_v2.py`: ULP-scale loop-local endpoint identity and complete position remap.
- `inference_v06.py` / `infer_pointer_v06.py`: SI decode before rounding/projection/Executor; one-slot feedback, checkpoint grammar dispatch.
- `train_pointer_v06_ddp.py`: `--unified-initialization`, `--unified-config`, `--numeric-role-overrides`. Existing resume only within the same experiment; no old optimizer transfer.
- `probe_pointer_pre500k.py`: shared factory, bounded budget, explicit .1/.01/raw/OFF arms, full-bank metrics.

Known validation scope: 83 unique CPU tests; five successful final GPU minibatches (nine updates including discarded attempt); no real paired GPU example; no controlled learning run; 4/4 NURBS GT closure, ordinary curves, complete 17-Action GT solid/STEP, one actual prescribed-grammar neural translation. BF16 cache scalar difference remains 0.508–2.989mm. Unified multi-GPU trainer was not launched.

The small delivery manifest hashes package files only; `MANIFEST.json` is excluded from its own recursive hash list. `PACKAGING.json` records successful listing/extraction/hash validation outside the archive. Original source/data worktrees and published indexes were not changed.
