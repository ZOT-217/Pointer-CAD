# Four-GPU final training preparation

Use the committed integration worktree and the single final supervision output.
The configuration is generated from `production-report.json`; the action guard
includes conditioning tokens and rounds the measured Train maximum up to 256
positions. Validation uses its own measured bound if larger. Test statistics do
not set training or Validation limits.
It never truncates. The existing zero-loss oversized sampler-slot policy remains
in place. Historical 19,308-position statistics are not used.

Qwen3.5-2B initializes only from the verified fresh step-0 backbone. Value Head
and Value Embedding are fresh. GNN and graph-enriched owner/entity feedback are
ON, no-repeat is ON, A+ and random ordering are OFF. Task LR 1e-4, LoRA LR 1e-5,
AdamW settings, global batch 16, four-rank DDP and exact resume behavior remain.

No GPU job or ACP job was launched by integration. Allocate the four GPUs manually.
The following exact commands use the verified `/mnt/afs/L202500475` paths. They
make no claim of assets staged into an unconfirmed collaborator/PhD workspace.
The Python runtime, Qwen weights, step-0 checkpoint and immutable Native/RGB
locators must resolve on the allocated machine. The launch receipt logs each GPU;
GPU memory sufficiency is established by the single planned smoke, not CPU tests.

Fresh launch (one four-GPU smoke, then production only if the smoke succeeds):

```bash
cd /mnt/afs/L202500475/Pointer-CAD-unified-token-final-20261104
bash scripts/acp/train_unified_v1_4gpu.sh \
  /mnt/afs/L202500475/experiments/unified-token-final-training-20261104
```

The smoke covers all twelve operation families, the full actual longest Train
action, a 2,051-pole NURBS action, and the exact-topology receipt case. It makes
two optimizer updates in its isolated output only. Production separately starts
from fresh step 0; it never continues smoke weights.

Resume production, without rerunning the smoke:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-unified-token-final-20261104
scripts/run_unified.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_unified_v1 --config configs/unified_v1/production.json \
  --output /mnt/afs/L202500475/experiments/unified-token-final-training-20261104/production \
  --resume /mnt/afs/L202500475/experiments/unified-token-final-training-20261104/production/step-00000500.pt
```

Replace the explicit step filename with the completed checkpoint being resumed.
Use the standalone evaluator and frozen Val subset described in `VALIDATION.md`
between saved-checkpoint training/resume invocations, on the same allocation.
Do not use Test to choose checkpoints or parameters.

Before launching, review `NUMERIC_PRECISION.md`: several legitimate source
features retain 32–38 mm distortion under the mandated frozen Numeric-r2 codec.
CPU correctness, operation execution and gradient tests do not establish learned
accuracy or geometric precision acceptable for all uses.
