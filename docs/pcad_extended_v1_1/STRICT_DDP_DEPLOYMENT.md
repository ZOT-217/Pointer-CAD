# Strict overlay DDP deployment

Base representation: Session A 91aeb481aa713f7693bed47349c2d7bdd5a6985e.
Existing training infrastructure reused from 0d70830c71a84702bafcc4d81d2ea67707dd7b49:
PCAD train/launch/runtime scripts, token_v1_distributed, exact original action_blocks,
checkpoint/RNG/optimizer logic, model forward idle anchor and Native activation
checkpoint with BN buffer restoration. Original DDP provenance: 7699e73.

Only interface changes: finalized strict indexes and attached conditioning assets,
strict checkpoint contract, current token metric names, required smoke selections.
Strict grammar, normalization, candidate semantics, point inputs and losses remain
from Session A. No copied legacy datum model code. No Test examples in training.

Four ranks, microbatch1, accumulation4, global16 action/End samples, 3 epochs.
AdamW LoRA1e-5 / other1e-4, constant LR, clip1, context20992; save/validate500.
The launcher does metadata admission, two fresh DDP startup updates (including
longest Train action plus converted cplane and retained pface), then a fresh
production initialization. Startup checkpoints cannot resume production.

Validation of the new integration: 4-process CPU/Gloo accumulated DDP equals
serial through unused branches, an idle partial rank and checkpoint roundtrip;
3 admission/checkpoint tests pass. Actual GPU/NCCL capacity remains unverified
until the allocated-job startup succeeds. No GPU training has run in preparation.

CLI (from deployed execution code):
`scripts/launch_pcad_rgb_point.sh CONFIG PRODUCTION [RESUME_CHECKPOINT]`.
Production trainer: `scripts.train_pcad_rgb_point`, not serial pcad_train.py.
Full stdout/stderr and per-rank smoke action evidence are retained on AFS.
