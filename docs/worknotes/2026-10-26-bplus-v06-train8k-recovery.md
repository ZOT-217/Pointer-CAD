# Train8K interruption fixes and manual recovery

## Observed state

Original run: `/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context`.

The first invocation reached optimizer step 5,240 before failing in a valid face-only BRep at the next update. The latest complete checkpoint is `step-00005000.pt`, epoch 0, action cursor 40,000. Subsequent invocations did not advance training: one received SIGTERM during startup, and the latest failed the rank-1 exact-restoration check. ACP scheduler pause is user-reported; the failed training processes have exited.

Keep the ACP task paused while replacing its startup command below. Preserve the task and original output. Resume from step 5,000, replaying 240 unsaved updates; this is 11.22% of the 44,548-update run already saved. No training or ACP resource allocation was performed during this repair.

## Two fixes

1. `restore_checkpoint` compared a shared BatchNorm buffer alias against rank 0's checkpoint after correctly restoring rank-local buffers. `brep.edge_fuse` and `brep.graph_encoder.fuse` share the same module; `state_dict()` includes both aliases, whereas default `named_buffers()` deduplicates. The exact parameter comparison now recognizes all buffer aliases. Exact parameter, optimizer, scheduler, rank-local buffer and RNG checks remain active.

2. `sample-39549` has valid states with faces but no face-adjacency graph edges. Its action 2 has one face and one loose edge; action 3 has three faces and three loose edges. The curve encoder previously tried to reshape a zero-element tensor. UVNet now skips empty adjacency-edge branches, retains face graph processing and face outputs, and emits correctly shaped empty edge outputs. A singleton face uses the existing loose-curve convention of duplicating inputs for training BatchNorm statistics and retaining only original graph outputs. Loose-edge processing and pointer candidate construction are unchanged. Ordinary nonempty graphs follow the same computation as before.

No samples, targets, losses, model parameters, optimizer, global batch, learning rate, scheduler or epoch count were changed. Native BRep source is now included in checkpoint source provenance.

## Recovery checkpoint and provenance

Prepared continuation output:

`/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training-recovery-20261026/train8k-ddp2-owner-state-context`

The original checkpoint and logs remain intact. `scripts/prepare_pointer_v06_train8k_recovery.py` made a separate checkpoint copy with only the source SHA map updated for the two fixes and Native source tracking. It checked original source identities against `0e470d2e1f96e93e60439f9496dd197c1b2e4016`, rejects unrelated training source edits, and reloaded the copy to verify every other serialized payload exactly, including weights, optimizer, scheduler, per-rank RNG, cursor and action-order hashes. It also verified all non-source metadata unchanged. This is an explicit provenance migration, not disabling trainer identity checks.

`recovery-provenance.json` records original and recovery paths plus both source maps. The recovery metrics contain exactly steps 1–5,000 and the corresponding checkpoint event. Historical E1 reports are copied unchanged and retain their original provenance; unsaved steps 5,001–5,240 and failure logs remain in the original directory. Re-running preparation refuses to overwrite the recovery directory.

## Manual ACP continuation

Replace the ACP startup command with:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
bash config/pointer_v06_train8k_recovery_ddp2_acp.sh
```

Then resume/restart the workload manually with two 80 GB H100 GPUs. The wrapper requires the prepared checkpoint and provenance file, delegates to the existing launcher, and resumes the latest checkpoint in the recovery directory on subsequent invocations. Do not use the old output directory with the fixed source, because its original source identity intentionally differs. Keep this training source revision fixed after resuming.

The existing launcher persists full stdout/stderr under the recovery output's `logs/launch-*`, with structured `metrics.jsonl` alongside checkpoints. Expect startup `global_step: 5000` on the first recovery launch, then optimizer step 5,001. Full-run settings remain 2 epochs, 44,548 updates, global batch 8, checkpoint every 500 and E1 every 3,000 updates plus epoch boundaries. At step 22,274 it saves `step-00022274.pt` and writes `fixed-eval-step-00022274.json`, then continues epoch two. There is no first-epoch stop or new step limit. Final checkpoint/report paths use step 44,548 in the recovery directory.

## Minimal verification

- 59 CPU tests passed across `test_pointer_v06_recovery.py`, `test_pointer_v06_consumer.py`, `test_pointer_v05_ddp.py`, `test_pointer_v05_consumer.py` and `test_pointer_v05_scaleup.py`. Coverage includes both rank-local alias cases, rejection of real parameter corruption, face-only training/evaluation forward/backward, and the existing two-rank CPU continuation test.
- Loaded only the actual failing record, `sample-39549`. Its action-2 and action-3 Native branches passed CPU forward/backward with the trainer's non-reentrant activation checkpoint and buffer restoration context; outputs and gradients were finite.
- Compared old/new Native models on an ordinary three-face, four-directed-edge graph with identical weights and RNG: outputs, every parameter gradient and BatchNorm buffers were bitwise equal.
- Recovery payload was reloaded and checked exactly against the saved step-5,000 payload. Bash syntax and a stub Python launcher capture verify the manual recovery command and full-run arguments without starting torchrun.
- No Qwen GPU forward/backward or actual H100 resume was executed on CCI. GPU startup and continuation remain to be observed after manual ACP scheduling. No full-corpus validation, historical evaluation rerun or full training was performed.
