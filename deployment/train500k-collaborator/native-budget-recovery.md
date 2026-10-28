The 2026-10-27 production invocation completed 2,482 updates (39,712 Actions)
before rank 2 failed preparing update 2,483. The full console and rank logs
are preserved under the original output directory. The exception was the
Native V2 decoder's 256 MiB state budget, not an observed CUDA OOM.

The failing example is Zero2CAD `sample-57003/000/v000`, Action 150. Its
certified Native state has 7,534 faces, 20,981 edges, and 10 loose edges:
279,116,288 bytes of float32 features (266.2 MiB). On the collaborator CCI,
the original limit reproduced the failure; a 320 MiB limit decoded the
complete state in 3.21 seconds. No supervision, candidates, or assets changed.

`B4_NATIVE_MAX_STATE_BYTES` now controls the complete-state decode budget,
within 256–512 MiB. Unconfigured callers retain the 256 MiB default. Owner
cache and per-member bounds remain unchanged. The deployment launcher uses
320 MiB. This is a CPU admission limit, not a guarantee of GPU capacity.
The completed run had already peaked at about 60.6 GiB allocated GPU memory.
The failing state still requires a real GPU forward/backward after recovery.

The latest complete checkpoint was step 2,250, cursor 36,000, epoch 0.
`migrate-native-budget-checkpoint.py` creates a separate checkpoint directory
and changes only the Native bridge source hash in metadata. It verifies all
other recorded runtime source hashes, selection hash, and expected cursor and
step. Model, optimizer, scheduler, RNG, buffers, and order identities stay
unchanged. The original checkpoint and original run remain intact. The new
directory starts a fresh metrics file; earlier logs remain in the old directory.
Recovery repeats 232 completed updates. Full schedule remains 62,502 updates.

After the checkpoint migration receipt exists, manually submit the same
four-H100 ACP environment/mounts and run:

```bash
bash /mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/transfer/resume-native-budget.sh
```

The new output is `checkpoints/train500k-actions-ddp4-batch16-native320m`
inside the dedicated workspace. Watch for `startup` with `global_step=2250`
and the new checkpoint path, then progression beyond step 2,483. This change
does not launch ACP or training. Subsequent runtime failures must be examined;
do not silently skip Actions or remove complete records.
