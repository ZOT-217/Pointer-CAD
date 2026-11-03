# Integration and reproduction

Worktree: `/mnt/afs/L202500475/Pointer-CAD-unified-token-numeric-sketch-20261104`
Branch: `repair/unified-token-numeric-sketch-20261104`
Base HEAD recorded before any changes: `274d22c2359741b179dbf8210605e107facaf4a5`.

Apply the handoff patch to that base, or merge the repair branch. Do not modify the original unified worktree/shared branch. The existing model, trainer, compiler and worker import `token_v1.VERSION` and its vocabulary dynamically. No neural heads were added. The changed label/value vocabulary requires fresh step-0 initialization and new supervision; old compiled tokens and checkpoints must not be reused. Existing format/vocabulary guards enforce this in the data loader/model/checkpoint loader. The 11 CPU tests include the original causal two-head loss and same-step Pointer tests.

Run from the repair worktree:

```bash
CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh -m pytest -q \
  tests/test_token_v1.py tests/test_token_v1_numeric_repair.py

# Frozen bounded cohort only: 114 failures + 80 successful controls + 7 contract records.
python3 scripts/repair_token_v1_probe.py --split all --tag reproduction-codec
PYTHONPATH="$PWD/scripts:$PWD" /root/miniconda/envs/cadquery2crs/bin/python \
  scripts/repair_token_v1_geometry.py --split all --tag reproduction-geometry --no-metrics
PYTHONPATH="$PWD/scripts:$PWD" /root/miniconda/envs/cadquery2crs/bin/python \
  scripts/repair_token_v1_geometry.py --only sample-29574 --tag reproduction-large-nurbs
PYTHONPATH="$PWD/scripts:$PWD" /root/miniconda/envs/cadquery2crs/bin/python \
  scripts/repair_token_v1_nurbs.py
```

The handoff includes `evidence/cohort.json`; restore it to `outputs/numeric_repair/cohort.json` for reproduction. The original codec snapshot used for failure reproduction is also in evidence. `--prepare` regenerates only the bounded membership selection by reading canonical indexes. It does not reconstruct assets. The two additional real NURBS records are also listed in `evidence/nurbs-extra-cohort.json` for portable reproduction.

For future supervision integration, use the existing `scripts/compile_unified_v1.py` against original certified B+ and the original sketch-v22 compilation **prefix only**, into a distinct `mixed500k-v3-unified-token-numeric-r2-*` directory. Keep the published Train/Val/Test indexes unchanged. The compiler preserves all actions and does not truncate. Replace training/smoke configuration `compiled_train` paths with those new completed outputs; do not point repaired code at the old incomplete v1 output. No full split compilation or GPU job was run for this repair. Existing production incomplete markers remain unchanged.

Example for an explicitly prepared bounded index (not a full split):

```bash
python3 scripts/compile_unified_v1.py \
  --index /path/to/bounded-train-index.jsonl \
  --source-compiled /mnt/afs/L202500475/supervision/mixed500k-v3-sketch-v22-contract-20261103/train \
  --output /path/to/NEW-numeric-r2-bounded-output --workers 4
```

When subsequently authorized to release full supervision, retain the existing oversized-action policy, derive new lengths from the repaired compiler, and refresh both production and smoke inputs/configuration. The historical 18,735-token action is not a new-repair maximum; this task reports only bounded lengths. No four-GPU admission claim is made.

Save the current project/session without touching other sessions or global databases:

```bash
bin/save-codex-state.sh
```

The wrapper now resolves the **current** session ID and repair worktree instead of the previous hardcoded session/worktree. It writes a receipt, sanitized user/assistant/tool transcript, current revision, diff and report to `outputs/numeric_repair/session-saves/`. Session transcripts remain on AFS and are excluded from the compact handoff archive.
