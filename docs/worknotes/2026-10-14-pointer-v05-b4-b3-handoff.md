# Separate B3 manifest-extension handoff

Owner: `cadquery2crs-pointer-v02`, starting at accepted B3 commit
`88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27`. This is a separate task from the
VLM consumer. No extension is implemented in this VLM worktree.

Accept an explicit manifest containing exactly 32 trusted A-line admission
anchors: the eleven accepted records plus 21 additional certified records.
Retain `native-v2-b3-pinned-evidence-v1` anchor semantics, all five artifact
hashes, execution/run/replay identity and the current admission contract.
Manifest membership must be explicit; the VLM consumer supplies no discovery
or OCC replay.

The existing eleven anchors are in
`cadquery2crs-pointer-v02/tests/fixtures/native_v2_b3_records.json`.
Additional bounded A-line evidence is available under
`cadquery2crs-corpus/native-v2-diagnostics/routine-50-20261013T183325Z-1-204/`:
`routine-report.json`, `post-run-review.json` and per-task
`sidecars/manifest.json`. The reports contain 50 published, verified records
and 671 actions. These are candidates for B3 admission; their A-line status
alone does not constitute a v0.5 overlay release.

A concrete candidate input is
`docs/audits/2026-10-14-pointer-v05-b4-consumer/proposed-b3-32-anchor-manifest.json`.
It contains the eleven accepted anchors and 21 additional A-line anchors,
selected deterministically among 49 remaining rollout records with verified
image-index identities by minimum action count, then maximum FACE bank size,
then identity. The 21 add 140 actions and 377 A-line pointer claims; the
proposed total is 255 actions. Each of their five local artifact hashes was
recomputed read-only and checked against its Native sidecar manifest when
available. `proposed-b3-32-selection.json` records the chosen identities and
sizes. This manifest is **pending B3 admission**; its existence is not a
claim that any of the 21 has a certified v0.5 overlay or a successful VLM
forward/backward.

The smallest requested B3 change is manifest-driven membership in the
existing evidence reader/release writer, replacing the eleven-record bound
with an explicit bounded 32-record request. Reuse current verification,
overlay compilation, serialization and atomic immutable publication. Keep
the representation, v0.5 schema, source CRS and Native sidecars unchanged.
Reject duplicate anchors, mixed execution evidence, changed packs, ambiguous
bindings and overwrite attempts using the existing admission rules.

Deliver the trusted anchor manifest, accepted compiler commit/source hashes,
immutable release directory and manifest, per-record verification results
and exact membership/counts. The VLM bridge already accepts an explicitly
trusted compiler commit and checks its source bytes against the release.
If the anchor or release schema changes, agree the reader change separately.

Acceptance: all 32 records verify without replay, the original eleven retain
their associations, repeated serialization is deterministic, immutable
publication refuses overwrite and no frozen sidecar changes. Verify image
pairing separately using the existing image index; CAD admission alone does
not establish available images.

After admission and separate run authorization, the conditional VLM recipe
is `config/pointer_v05_micro_overfit_32.sh`. Supply `B3_RELEASE`, `B3_ANCHORS`,
`B3_COMPILER_COMMIT`, `B4_ARROW_ROOT`, `B4_MODEL_ROOT` and
`B4_VERIFIER_PYTHON`; optionally override `B3_SOURCE`, `B4_CORPUS_ROOT`,
`B4_PYTHON` and `B4_RUN_OUTPUT`. It requests 32 complete records, eight epochs, at most 512
optimizer steps, accumulation eight, bf16, rank-eight language LoRA and the
existing AdamW/CosineAnnealingLR path. It saves every step and persists full
invocation output. Add `--dry-run` for release/image preflight or
`--resume <checkpoint>` for an identical run configuration. This recipe has
not been launched.

The later research report should compare first and last complete passes by
grammar, pointer kind, parameter/geometry scalar type and unit, structured
record type and TEXT when present. Report denominators, trainable/active
gradient coverage and checkpoint recovery. A 50% channel-loss reduction,
95% pointer top-one and 98% grammar accuracy are experimental targets.
Numerical MAE remains separated by type and original unit. Finite losses
alone do not establish learning. Failure to reach these targets does not
invalidate a correctly verified consumer implementation.
