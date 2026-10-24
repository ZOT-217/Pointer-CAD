# sample-20329 Numerical Prefix Drift Rescue

## Status

CPU preparation and the writeback regression test are complete. ACP B/C results are **not yet measured**; the user starts the GPU job manually. A reuses the earlier 53-Atom baseline and will not be rerun.

Fixed condition: final checkpoint `step-00010966`, sample-20329 first Sketch, GT prefix through Atom 53, BF16/FlashAttention 2, Qwen KV Cache OFF, greedy decoding, reference CAD Worker, 48 new Atom limit, 90-second branch timeout.

| Mode | First deviation | Numeric replacements | Curve-4 margin / prediction | `<es>` legal / selected | Closed / committed | Atoms / warm seconds |
|---|---|---:|---|---|---|---|
| A baseline, reused | Atom 56 numeric: `-0.04` -> `-0.02464417` | 0 | `+9.481` / `<sx>` | Yes / No | No / No | 48 / 5.064 |
| B all aligned scalars | ACP pending | ACP pending | ACP pending | ACP pending | ACP pending | ACP pending |
| C first scalar only | ACP pending | ACP pending | ACP pending | ACP pending | ACP pending | ACP pending |

In A, `<es>` remained legal at the matched fourth-Curve decision. The prior run did not close or commit before reaching its 48-Atom bound. Exact A scalar tokenization will be reconstructed from the saved trace using the same tokenizer when the B/C job loads the processor; it is not claimed as captured in the earlier run.

B replaces each numeric value only while prior discrete Atoms remain aligned with GT. C replaces only the first numeric slot after the seed, Atom 56 (`-0.024644171819090843` -> `-0.04`). Neither intervention selects or inserts Grammar Atoms. The probe logs raw model values separately from the values actually serialized into Qwen context; the replacement Subtoken IDs are checked against the IDs appended to `action_ids` and embeddings.

## ACP Command

Run once from the current inference worktree in a manually started single-GPU ACP job. The output directory is currently unused.

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=15s 8m /root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_v06_numeric_rescue.py \
  --manifest benchmarks/pointer_v06_termination_learning_20261023/manifest.json \
  --baseline-summary /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/summary.json \
  --baseline-trace /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-3.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --b3-source /mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --device cuda:0 --max-new-atoms 48 --branch-timeout-seconds 90 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-numeric-rescue-20329-20261024
```

The job writes `summary.json`, `results.jsonl`, per-branch Traces and a measured `report.md`. No full CAD or IoU result is assumed.
