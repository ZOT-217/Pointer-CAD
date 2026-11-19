# B+ v0.6 Approximate Numeric Feedback Probe

This is a single-sample diagnostic, not a geometry-quality benchmark. It compares the saved raw-format baseline with `.6g`, then tries `.3f` only if `.6g` does not close and commit the Sketch. If either prefix run commits, the same mode is tested through `image_to_cad` from empty state, limited to the first Action.

The checkpoint is `step-00010966.pt`; the request starts from the first Sketch's GT prefix through Curve 3 (53 Atoms), with BF16 FlashAttention 2, Qwen cache OFF, reference Grammar Worker, greedy prediction, no per-Action Atom bound, and a 900-second wall-time limit per request. Only scalar `LENGTH` outputs in local Sketch Line endpoint coordinates use the selected approximate format. All other scalar and Record values retain the raw `.17g` serialization.

## ACP Command

Run manually on one allocated CUDA GPU:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=15s 50m /root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_v06_numeric_feedback.py \
  --manifest benchmarks/pointer_v06_termination_learning_20261023/manifest.json \
  --reference-summary /mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-numeric-rescue-20329-20261024/summary.json \
  --checkpoint /mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --b3-source /mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --device cuda:0 --wall-timeout-seconds 900 \
  --output-dir /mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-approx-numeric-feedback-20329-20261024
```

The raw A row is reconstructed from the saved Numeric Rescue summary and prefix trace; its generated Qwen Subtoken total is re-encoded with the loaded checkpoint tokenizer because the old trace did not store that total. No raw GPU run is repeated. The runner also reuses the saved image paths. It stores each new prefix trace separately, plus the optional `image_to_cad` generation trace, `summary.json`, `results.jsonl`, and a generated report. A timeout is recorded as time-censored. No ACP job has been started by Codex.

Curve-4 margins are marked `matched` only when all prior discrete Atoms match the GT prefix; scalar value differences are allowed. A different curve/Grammar branch is marked `unmatched` and is not interpreted as a same-position margin comparison.

## Result Status

GPU execution is pending. Preparation checks are recorded in `docs/worknotes/2026-10-24-bplus-v06-approx-numeric-feedback.md`.
