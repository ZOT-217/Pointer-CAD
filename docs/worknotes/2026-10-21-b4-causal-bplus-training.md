# B4 canonical B3 v0.6 training handoff

Date: 2026-10-21. B4 source: `Pointer-CAD-pointer-v05-b4-ddp-training`,
accepted DDP baseline `3182811fb1960eeb84d0b9c1c711692d3071a523`.
B3 source: `cadquery2crs-b3-causal-bplus-20261021` at
`1a358209307e32d377aaff8325e5c3df70da4e51`, with the narrow archived
CRS-byte/selection-locator regeneration fix at
`af58b1b62a90d5f43b9a270e358b92c6a7d41918` in
`cadquery2crs-b3-v06-crs-byte-identity-20261021`. The latter does not change
the pointer/0.3 grammar, CandidateKeys, or certified Native identity.

## Direct training contract

`models/crs_pointercad/native_v06.py` consumes published B3
`native-v2-pointer-v06-overlay-v1` JSON directly from a versioned selection.
It verifies the exact 121-label grammar digest, supervision/producer version,
physical and execution identity, CRS digest association, Native record-pack
identity, pointer proof association, and certified bank key/order. No B4
v0.5-to-v0.6 conversion or Native regeneration occurs. The inherited
`PackedV2Record` bridge supplies pre-action execution-local states.

`Stage2QwenCollator` preserves every B3 atom span. Grammar CE predicts all
finite atoms, including six typed pointer markers, `<result_bodies>`,
`<results_end>`, `<es>`, and `<em>`, at the preceding Qwen position. The
matching existing typed Pointer Head ranks the full certified bank at the
marker's last subtoken; selected-candidate feedback begins at the next
subtoken. Kind is read from the generated marker, while the target kind is
used only to check the supervised head/bank. Scalar, structured-record, and
TEXT ownership retain their B4 v0.5 loss paths. Each final Body ordinal is an
`INTEGER/integer` `ResultBodyOrdinal` scalar prediction in the final action.
Its loss uses Smooth L1 with unit threshold within the existing mean over
scalar sites, since raw ordinal MSE at observed roots 19 and 30 would dwarf
the grammar and pointer terms at initialization. Other scalar sites retain
MSE. The last action input includes the separate `<em>` terminal target.

`scripts/train_pointer_v06_ddp.py` uses the accepted action scheduler, loss
normalization, variable-head DDP wrapper, Owner Context, Native UV-Net,
activation checkpointing, BF16 policy, per-rank checkpoint state, and fixed
teacher-forced E1. It initializes from the original pretrained Qwen2.5-VL
backbone. LoRA, UV-Net, grammar/pointer/numeric/Owner heads start fresh; no
v0.5 optimizer or scheduler state is reused. The Grammar Head has 121 rows.
Checkpoint format `pointer-v06-b4-owner-ddp-ce-v1` records the grammar labels,
digest, B3 commits, selection hash, model shapes, and fresh initialization.
Automatic resume accepts only an identical v0.6 checkpoint and experiment
configuration. The launch wrapper has no default wall-time stop.

## Data and launch

The durable smoke selection is
`/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data-smoke/selection.json`:
four physical Train2K samples, 57 actions, 90 pointers, and two fixed E1
samples. It reuses original CRS, certified Native packs, and eight-view images.
The completed full Train2K selection is
`/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data/selection.json`:
the same 2,048 physical training identities and 128 held-out E1 identities
as the prior selection, with 43,857 actions per epoch under a new v0.6
release identity. Recreate or resume its overlays with the Python 3.11 CAD
environment (existing files are checked and reused):

```bash
cd /mnt/afs/L202500475/Pointer-CAD-b4-causal-bplus-training-20261021
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/cadquery2crs/bin/python scripts/prepare_pointer_v06_train2k.py \
  --output /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data
```

From a user-managed two-GPU allocation, start the fresh experiment:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-b4-causal-bplus-training-20261021
bash config/pointer_v06_ddp_acp.sh ddp2
```

Run that same command again to resume from the latest complete v0.6 checkpoint.
The default selection is `.../data/selection.json` and the output is
`.../training/train2k-ddp2-owner-state-context/`. Every invocation has its
own `logs/launch-*/console.log` and torchrun rank logs. Structured metrics
are in `metrics.jsonl`, checkpoints in `step-XXXXXXXX.pt`, and fixed E1 reports
in `fixed-eval-step-XXXXXXXX.json`. The wrapper requires a complete 2,048/128
selection and uses global batch eight, two epochs (10,966 updates over the
selected action schedule), LR `1e-4`, checkpoint every 50 steps, and fixed
E1 every 800 steps plus start/end boundaries.

Standalone fixed E1 after the first scheduled step-800 checkpoint:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-b4-causal-bplus-training-20261021
/root/miniconda/envs/PointerCAD/bin/python scripts/evaluate_pointer_v06_fixed_e1.py \
  --selection /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data/selection.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00000800.pt \
  --report /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/manual-e1-step-00000800.json
```

E1 remains teacher-forced. Physical held-out identities are preserved, but
v0.6 grammar and final-root targets changed; prior v0.5 E1 scores are
historical baselines rather than numerically equivalent targets.

## Focused evidence

The B3 archived sample-03000 fixture has 17 actions, 61 typed pointers, the
same ordered pointer kind/index/external keys as v0.5, and final root
`body_000030`. Qwen tokenizer spans split pointer markers into 3, 4, or 6
subtokens; all pointer feedback starts after their full spans. `<em>` is
owned by the final action, and ordinal 30 has an integer scalar target.
The real eight-view Qwen processor collated a certified four-action sample
with eight image grids and 648 visual positions without loading a Qwen
checkpoint. Real certified pre-action Native states produced finite CPU
losses and optimizer updates for a final PROFILE/BODY action and a four-EDGE
action. Grammar, typed Pointer, scalar, UV-Net, and EDGE Owner Context
components received gradients as appropriate.
After full preparation, B4 loaded the completed 2,048/128 index and the
first/last train and E1 overlays; it opened the last train record's certified
final-action Native state (30 faces, 24 edges).

Focused tests: `tests/test_pointer_v06_consumer.py` (3 passed), existing
`test_pointer_v05_consumer.py` (28 passed), and network-independent
`test_pointer_v05_ddp.py` cases (16 passed). The existing two-process Gloo
test could not resolve a local address in the sandbox; an outside-sandbox
retry was interrupted before it ran. No GPU training, ACP job, full Qwen
checkpoint load, or OCC replay was performed.

## Decoder-facing contract

The next inference session should consume the B3 `CausalGrammarV03` contract
from `cadquery2crs-b3-v06-crs-byte-identity-20261021` and this checkpoint's
ordered 121 labels. Predict a grammar atom from the current prefix. On a
typed pointer marker, query that kind's live execution-local bank, select an
external key, and inject its feedback after the marker's final Qwen subtoken
before continuing. Numeric/TEXT predictions must be serialized to Qwen
subtokens before later decisions. Inline `RESOLVED_GEOMETRY` geometry comes
from the selected candidate. At `<es>`, lower/execute the parsed action and
refresh Native, Owner, and CandidateBank state. At the final
`<result_bodies>`, predict integer Body ordinals, validate them after the
last action, then accept `<em>`. This one decoder should serve eight-view
image-to-CAD and eight-view partial-state continuation. The Python 3.9 model
and Python 3.11 CAD executor remain separate; CAD execution is outside this
training change.
