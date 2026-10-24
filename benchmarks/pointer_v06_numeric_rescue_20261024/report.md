# sample-20329 Numerical Prefix Drift Rescue

## Status

A and B have actual GPU results. B completed and wrote its Trace; the process then crashed in progress printing because `flush=True` was passed to `json.dumps`. C did not start, so the failed command is not evidence of a C generation failure. The runner now supports `--resume`, validates and reuses B, and runs only missing branches. A is reused from the earlier 53-Atom baseline.

Fixed condition: final checkpoint `step-00010966`, sample-20329 first Sketch, GT prefix through Atom 53, BF16/FlashAttention 2, Qwen KV Cache OFF, greedy decoding, reference CAD Worker, 48 new Atom limit, 90-second branch timeout.

| Mode | First deviation | Numeric replacements | Curve-4 margin / prediction | `<es>` legal / selected | Closed / committed | Atoms / warm seconds |
|---|---|---:|---|---|---|---|
| A baseline, reused | Atom 56 numeric: `-0.04` -> `-0.02464417` | 0 | `+9.481` / `<sx>` | Yes / No | No / No | 48 / 5.064 |
| B all aligned scalars | Raw model first differs at Atom 56; written context remains GT-aligned | 4 | `-9.102` / `<es>` | Yes / Yes | Yes / Yes | 11 / 4.726 |
| C first scalar only | Not run | Not measured | Not measured | Not measured | Not measured | Not measured |

In A, `<es>` remained legal at the matched fourth-Curve decision. The run did not close or commit before reaching its 48-Atom bound. B changed the context values at Atoms 56, 58, 60, and 62 to GT values, then selected legal `<es>` at the corresponding fourth-Curve decision. Its margin shifted by about `-18.583` logits from A. The Sketch committed as an action, but this is not a complete CAD result and provides no geometry or IoU measurement.

| Atom | Numeric role | Model -> written GT | Subtokens |
|---:|---|---|---:|
| 56 | `start_point.x` | `-0.02464417` -> `-0.04` | 21 -> 5 |
| 58 | `start_point.y` | `0.01068375` -> `0.04` | 20 -> 4 |
| 60 | `end_point.x` | `-0.02814622` -> `-0.04` | 20 -> 5 |
| 62 | `end_point.y` | `-0.00772366` -> `-0.04` | 21 -> 5 |

All four interventions were applied through the normal numeric serialization and context append path. This result supports numeric-prefix rescue on this sample, but it does not isolate value magnitude from the changed serialized token sequence. C is still needed to test whether correcting Atom 56 alone is sufficient.

B replaces each numeric value only while prior discrete Atoms remain aligned with GT. C replaces only the first numeric slot after the seed, Atom 56 (`-0.024644171819090843` -> `-0.04`). Neither intervention selects or inserts Grammar Atoms. The probe logs raw model values separately from the values actually serialized into Qwen context; the replacement Subtoken IDs are checked against the IDs appended to `action_ids` and embeddings.

## ACP Command

Run from the current inference worktree in a manually started single-GPU ACP job. `--resume` preserves the existing B Trace, skips B, and runs C; it refuses to overwrite a completed summary.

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
  --device cuda:0 --max-new-atoms 48 --branch-timeout-seconds 90 --resume \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-numeric-rescue-20329-20261024
```

The job writes `summary.json`, `results.jsonl`, per-branch Traces and a measured `report.md`. No full CAD or IoU result is assumed.
