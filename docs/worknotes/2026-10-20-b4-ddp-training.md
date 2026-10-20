# B4 Owner Context DDP Training Handoff

Date: 2026-10-20. Base: `2890101c3ec627d8944ab59914bb43788b133bf4` (completed Train512 and prepared Train2K Owner Context trainer). This worktree adds a separate distributed trainer; the original single-GPU trainer, launchers, model, CE, B3 data, and previous checkpoints are unchanged. No ACP allocation or GPU training was launched during implementation.

## Training Contract

`scripts/train_pointer_v05_ddp.py` uses the existing `CRSExpandedPointerCAD`, certified v0.5 action loss, CandidateBanks, action ordering, frozen Qwen visual encoder, LoRA, UV-Net, and zero-initialized 128-by-128 Owner projection. A small `ActionLossModule` places the complete trainable action loss inside `DistributedDataParallel.forward`; wrapping `CRSExpandedPointerCAD` without this boundary would miss its direct `forward_ragged` calls. The Qwen vision tower remains frozen and is encoded once per record/rank outside the DDP forward. The Qwen and Native activation checkpoints both use `use_reentrant=False`. DDP uses `find_unused_parameters=True`, because action types exercise different heads, and `broadcast_buffers=False`, because UV-Net BN buffers are rank-local. It does not use SyncBatchNorm. The existing per-action BN batch-stat E1 policy is retained.

For each epoch, the existing seed `20261016` shuffles records and preserves action order within records. Consecutive global blocks are assigned round-robin to ranks, rotating the starting rank by block. Every action occurs once, each rank receives the same or one fewer action than any other rank, and a final block with fewer actions than ranks uses a zero-loss forward on an always-active grammar parameter for idle ranks. That keeps reducer schedules equal without processing duplicate CAD actions or introducing optimizer state for an inactive head. Ranks use `no_sync()` on all but the final microstep, then clip gradients and perform one synchronized AdamW/cosine update. Each action's existing Pointer CE averages slots within that action. For `n` real actions in a block, the local loss factor is `WORLD_SIZE / n`, cancelling DDP's gradient average and preserving the global mean of action losses. The final partial block uses its actual `n`.

| Preset | GPUs | Global actions/update | Actions/rank/update |
| --- | ---: | ---: | ---: |
| `single_gpu` | 1 | 8 | 8 |
| `ddp2` | 2 | 8 | 4 |
| `ddp4` | 4 | 8 | 2 |
| `ddp8` | 8 | 8 | 1 |
| `ddp16` | 16 | 16 | 1 |

The trainer derives complete-epoch optimizer counts from the global action count, not the rank count. For Train512, 10,506 actions/epoch yield 1,314 updates at global batch 8 or 657 at global batch 16. For Train2K, 43,857 actions/epoch yield 5,483 or 2,742 respectively. The 16-GPU batch change is explicit; LR stays `1e-4`, while the cosine horizon follows the declared total update budget. A bounded `--max-steps` run uses that explicit step count as its cosine horizon. One-action-per-rank operation retains the existing per-action UV-Net BN behavior but has rank-local running buffers. Distinct rank dropout streams and reduction order can cause small numerical differences; different GPU counts are not bitwise equivalent.

## Checkpoint, Evaluation, and Timing

Rank 0 chooses the latest nonempty atomic `step-*.pt` checkpoint in the experiment directory and broadcasts that path. Every rank loads the same file, validates selection/order, effective batch, world and local world size, step/cursor, and model identity, then restores its own Python, NumPy, CPU and selected-device CUDA RNG and non-Qwen buffers. A changed GPU count or topology is rejected; start a new experiment for that case. Checkpoint publication gathers rank-local state and uses the existing atomic save routine on rank 0 only. Model tensor names are unwrapped, without `module.` prefixes. Step 0, configured intervals, E1 boundaries, and orderly stops are checkpointed. The same command resumes after preemption, finishes any missing final E1, and exits successfully if already complete. Metrics without a checkpoint are refused; a partial final JSONL row from an interrupted append is repaired before logging resumes.

Rank 0 evaluates the original fixed E1 train/heldout actions using the unwrapped model; other ranks wait, and evaluation errors are reported to all ranks. Strict/inclusive top-1, MRR, margins, training/validation identities, and denominators are unchanged. Training-only seconds cover image/state loading, forward/backward, clipping, AdamW, and scheduler steps. Separate rows record checkpoint/save time and fixed E1 time. The completion row includes training-only optimizer steps/s, global actions/s, the number of updates with an Owner-projection gradient, end-to-end invocation time, and peak allocated VRAM for each rank. Startup, E1, and checkpoint time are excluded from training throughput. Duplicate optimizer-step rows after a preemption are deduplicated by global step in the completion summary.

## Manual Launch

Run these inside user-provided ACP allocations; Codex does not request or start GPUs. Each preset writes to its own directory under `/mnt/afs/L202500475/experiments/pointer-v05-b4-ddp-20261020`. Each invocation retains its full console and per-rank logs under that experiment's `logs/` directory. Rerun the identical command after a natural preemption.

```bash
# One-GPU comparison: same 128-record selection, 80 updates, global batch 8.
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-ddp-training/config/pointer_v05_ddp_acp.sh single_gpu

# First real DDP trial: two GPUs, 80 updates, global batch 8.
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-ddp-training/config/pointer_v05_ddp_acp.sh ddp2

# Shared implementation at larger single-node counts.
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-ddp-training/config/pointer_v05_ddp_acp.sh ddp4
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-ddp-training/config/pointer_v05_ddp_acp.sh ddp8
```

The default trial uses the existing Pilot128 selection: 128 distinct records, 2,487 actions/epoch, and the original Arrow `image_0` through `image_7` protocol from the upstream physical `test` split. The 80-update prefix exposes 640 actions from the deterministic shuffled action order; both comparison commands use that same prefix. Fixed E1 still uses the same heldout 128 records. The trial saves a complete checkpoint at step 40 and continues **within the same allocation** to step 80; fixed E1 runs at steps 0 and 80. CPU/Gloo tests exercise step-checkpoint resume, so an intentional ACP restart is unnecessary. A full Train512 or Train2K run can use the same preset with `train512` or `train2k` as the second argument; those modes run two complete epochs and keep separate outputs. Train2K reads the existing frozen selection manifest without rewriting it.

For 16 GPUs on one node with 16 visible GPUs, use `B4_DDP_NNODES=1 bash config/pointer_v05_ddp_acp.sh ddp16` from this worktree. For two nodes with eight GPUs each, launch `bash config/pointer_v05_ddp_acp.sh ddp16` on both nodes after setting `B4_DDP_NODE_RANK` to 0 or 1 and setting identical `B4_DDP_MASTER_ADDR` and `B4_DDP_MASTER_PORT` to a reachable rendezvous endpoint. The repository does not identify ACP's node-rank variable, routable address, or open port, so no concrete two-node ACP invocation is verified. The launcher uses standard `torchrun --nnodes`, `--nproc_per_node`, `--node_rank`, `--master_addr`, and `--master_port`; it never uses `--standalone` across nodes.

Read the trial summaries after completion:

```bash
ROOT=/mnt/afs/L202500475/experiments/pointer-v05-b4-ddp-20261020
for PRESET in single_gpu ddp2; do
  OUT="${ROOT}/pilot128-trial-${PRESET}-owner-state-context"
  jq -s '[.[] | select(.phase == "complete")][-1] | {global_step, throughput, end_to_end_invocation_seconds, peak_vram_by_rank}' "${OUT}/metrics.jsonl"
  jq '{global_step, ordinary_unique_EDGE: .validation.groups.ordinary_unique_EDGE, EDGE: .validation.groups["type:EDGE"], duplicate_EDGE: .validation.groups["EDGE/identity:duplicate"]}' "${OUT}/fixed-eval-step-00000080.json"
done
```

Compare the two completion rows' **training-only** actions/s and steps/s, then inspect checkpoint and E1 time separately. The accepted Train512 reference was 2,628 updates in about 4h16m on one H100 MIG 3g.40GB with about 18.76 GiB peak allocated memory. It does not predict linear speedup on full GPUs; actual throughput and VRAM must be read from the user-launched trial. If the two-GPU run stalls at a synchronization boundary, misses Owner gradients when EDGE is exercised, fails final E1, or cannot resume from its checkpoint after a natural preemption, do not use its throughput as a scaling result.

## CPU Verification

`tests/test_pointer_v05_ddp.py` checks torchrun rank/device mapping, all preset action partitions and final partial blocks, the global loss factor, launcher isolation and rendezvous arguments, rank-0 save/E1 ownership, same-world checkpoint restoration, and clear world-size rejection. A two-process Gloo model uses non-reentrant activation checkpointing, a 16,384-parameter Owner projection, different active EDGE/FACE heads, `no_sync()`, and a one-action final block. Its synchronized gradients and final weights are checked against a single-process global-action mean, and an interrupted/resumed run matches an uninterrupted one exactly. The focused DDP suite passed 17 tests; existing Owner, Train512, Train2K, fixed E1, and checkpoint CPU suites passed 49 tests. No full model CPU training or real GPU training is part of implementation verification.
