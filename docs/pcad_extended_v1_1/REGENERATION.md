# Pruned CRS regeneration — current production contract

This amendment supersedes the historical single-terminal-STEP producer description. The immutable input is the frozen Mixed500K CRS JSON. Primary outputs are validated `pruned-crs.json` records. Exact Native and fresh v1.1 supervision are derived from these JSON records. No old Native, STEP, old supervision or upstream regeneration is required. RGB remains a locator; mesh and point clouds are untouched.

## Execution and result semantics

`pruning.prune` follows declared `result_bodies` through producers, predecessor edges and explicit inputs. Predecessors express provenance, not consumption. Unused Sketch Profiles/References, disconnected features, and unused selections disappear. Sketch remains an atomic commit. Derived feature/body/profile/reference IDs and action indices are rekeyed; selection IDs now follow the CRS validator's first-use order. The complete derived document passes `document_v07_from_dict`. CRS v0.7 has five top-level fields; parameters and construction geometry are inline in retained features or referenced selections, not independent top-level banks. Retained semantic fields are preserved; no generic deletion of unknown parameters is attempted.

Partial outputs of atomic operations still filter before producing derived JSON. Non-combining Mirror and similar histories with extra required live ancestors retain valid derived CRS and Native. As explicitly approved by the user, they are excluded from supervision with `pruning:final_live_body_mismatch`. No ancestor is removed to conceal this mismatch. The CRS executor uses explicit result roots for dataset final geometry; free model inference still returns its actually active set. Only records where these agree become train-ready.

`producer.compile_record` saves the validated derived document and source/ID provenance, then calls the existing `reconstruct_v07_document`. Validation is performed before that call; `validate=False` there avoids a duplicate schema pass, while existing causal execution, output arity, B-Rep validity and per-feature bounding-box checkpoints remain enabled. No quantized geometry repair or permissive validation is introduced.

The executor binds produced shapes to the CRS `body_outputs` declarations. Multi-result identities therefore come from execution, never STEP solid order or geometric guessing. Every prefix is sampled at the callback boundary, before later actions run. All retained committed Body versions remain available, including required historical owners. Sampling reuses the existing `sample_owner` implementation and affine transform. Reconstructed candidate geometry/locators determine whether an already sampled owner block can be reused; changed geometry gets a new block. Every array row retains the sampler's one-to-one CandidateKey checks.

Bindings are regenerated from each explicit source use-site against its actual reconstructed prefix. Existing CRS edge batch resolution is used for Fillet/Chamfer, and existing workplane/face resolution for plane and face selections. Native snapshots contain the existing five candidate banks and field-specific PlaneChoice views. Future bodies/references and removed branches never enter them. No persistent ResolvedGeometry bank is added.

The independent End sample remains `<em>`, after the last action commits. Its snapshot includes final and historical Body geometry, committed Profiles/SketchReferences, and transformed WorldDatum candidates, matching the inputs exposed by live inference. It has zero pointer targets/loss. No model, vocabulary, quantization, normalization, contrastive objective or selected-embedding feedback change is made.

## Files and stage accounting

Each record directory contains:

- `pruned-crs.json`: valid source-frame CRS v0.7, with complete declared roots.
- `provenance.json`: original CRS locator, source identity, ID map and source-step mapping.
- `normalization.json`: the existing global transform, plus local Sketch metadata after successful normalization for supervision.
- `native/`: sampled per-owner arrays and CandidateKeys; pre-action and post-final snapshots; committed declarations and exact reconstructed candidates.
- `reconstruction.json`: successful root/owner correspondence and checkpoint results, or exact execution failure.
- `execution-bindings.json`: regenerated use-site identities, when supervision is attempted.
- `supervision.json`: new grammar/value, pointer positives/NA sidecars, and independent End reference, only after successful compilation.
- `stages.json`, and `filter.json` on rejection: successful stages and precise failure stage/reason. Later filtering does not discard earlier products.

`pcad_shards.merge` emits separate per-split pruned-CRS, Native and train-ready indexes, stage counts and filtering reasons, multi-result coverage, sequence/candidate statistics and Native timing. Index merging requires completed shards; partial monitoring is explicitly labelled incomplete. `pcad_publish` copies only new derived products to the isolated `regenerated-01` AOSS namespace after completion; it preserves pruned-CRS products even when supervision failed. No publication has been launched.

## Focused evidence

32 existing/new CPU tests pass in `evidence/regeneration/tests.txt`, plus the additional committed-reference pruning test in `reference-test.txt` and one stage-index/publication test (34 total). Coverage includes singleton and multiple roots with no STEP/old Native, mixed cached/new owners, prefix candidate completeness, non-noop branch and selection pruning, retained ancestors, Sketch declaration pruning, safe Mirror filtering, exact reconstruction failure, independent EOS and free execution result roots. No GPU or optimizer was run.

`test08219` was regenerated from source CRS, preserving the nonzero-offset WorldDatum contract. The real seven-record check (`evidence/regeneration/representatives.json`) produced seven valid JSONs and seven Native records, six train-ready records, and one expected Mirror training filter. It covers a five-result 55-action record, single and multiple roots formerly missing terminal STEP, and all three earlier terminal FACE failures. Actual CPU GeometryEncoder reads of test08219 and a formerly missing-STEP record validate all bank embeddings, including End (`cpu-geometry-read.json`).

The three former FACE failures are all single-solid STEP imports. Their REVOLUTION surface exports fail NURBS conversion (2, 4 and 2 faces respectively), so the old candidate registry omits rows required by the sampler. Exact CRS reconstruction avoids that STEP import representation; all three now pass the unchanged identity validation. See `step-face-diagnosis.json`. This is not an owner-order mismatch and no CandidateKey check was weakened.

The original 5,447-record first shard is running in the isolated directory below with the local CCI quota of four CPUs. It is not complete; neither a final retention percentage nor full Mixed500K completion is claimed. Its process began before the logging-only change to completion-order index writes; its ordered index can wait behind a long record even as later records finish. Do not restart it. Remaining ACP jobs are prepared but not submitted.

## Full source membership and manual execution

The existing action-balanced eight manifests are reused by symlink, without rescanning assets or changing split membership. Baseline membership is 41,285 train / 768 val / 1,536 test records (43,589 total), and 500,018 / 13,811 / 27,050 actions. “500K” denotes the training action count, not 500,000 records.

New AFS root: `/mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01`.
New AOSS publication root: `/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1.1/regenerated-01`.

Use one user-submitted ACP CPU job per command, with 64 allocated CPUs, the primary AFS and existing AOSS input mount. The wrapper caps workers to the actual CPU quota and records complete stdout/stderr in distinct log files. Native tensor sampling is CPU-only. Request memory according to the retained record topology; the first local run uses a 64-GiB memory quota, and representative workers used under 1 GiB each. This is an observation, not a worst-case 64-worker memory guarantee.

```bash
cd /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1
bash scripts/pcad_regenerate_shard.sh 0
bash scripts/pcad_regenerate_shard.sh 1
bash scripts/pcad_regenerate_shard.sh 2
bash scripts/pcad_regenerate_shard.sh 3
bash scripts/pcad_regenerate_shard.sh 4
bash scripts/pcad_regenerate_shard.sh 5
bash scripts/pcad_regenerate_shard.sh 6
bash scripts/pcad_regenerate_shard.sh 7
```

Shard 0 is already running locally: do not launch its command again. Outputs refuse existing directories. Review its completed results before launching 1–7. Codex has not submitted any ACP job.

Monitor and compare only generated indexes:

```bash
bash scripts/run_pcad.sh -m scripts.pcad_regeneration_report \
  --shard /mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/shards/000 \
  --previous /mnt/afs/L202500475/derived/pcad-extended-v1.1/retry-01/shards/000
```

After all eight finish, assemble final split indexes and retention report:

```bash
bash scripts/run_pcad.sh -m scripts.pcad_shards merge \
  --manifests configs/pcad_extended_v1_1/regeneration \
  --shard-root /mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/shards \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/indexes
```

Then manual publication (not run):

```bash
bash scripts/run_pcad.sh -m scripts.pcad_publish \
  --final /mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/indexes
```

The local microfit config points to a newly regenerated Train record (`representatives-01/records/001446`), with Qwen3.5-2B and one GPU unchanged. It does not depend on full production and does not reuse historical compiled sidecars. No training is launched by this task.
