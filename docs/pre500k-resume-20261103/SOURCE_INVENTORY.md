# Recovered implementation inventory
Baseline 863b3be; original recovery worktree untouched; copied eight files to validation/pre500k-resume-20261103.

- models/crs_pointercad/numeric_v2.py: seven roles; target linear/asinh/log and exact analytic inverse; optional seeded integer classifier (257 classes in probe; unsupported counts rejected).
- models/crs_pointercad/training_v05.py: integer CE replaces integer scalar MSE; metrics report physical predictions.
- models/crs_pointercad/inference_v06.py: integer head argmax when present; inverse transform for other numeric outputs.
- models/crs_pointercad/unified.py: config installs transform registry and optional integer head on checkpoint load.
- scripts/prepare_final_validation.py: prior 36-record survey and 12-record cohort preparation. Reused outputs; not rerun.
- tests/test_final_numeric_roles.py: causal transform roundtrip and gradient reduction tests.
- bin/save-codex-state.sh and scripts/save_pre500k_session.py: non-interrupting saver, adapted in new worktree to current session/output only.

N1 preserves one numeric feedback slot, frozen real Qwen space anchor and calibrated residual gain. NumericEncoder encodes asinh(value/feedback_scale) + role embedding through MLP. T1 length target 0.1 m, feedback 0.05 m; angle pi. Knot target uses asinh(x/10), inverse 10*sinh(z); this is a global parameter transform, NOT [0,1] domain normalization. Repeated knots are retained without sorting or clipping. No unknown GT extrema used. Weight log/exp positive; no real nonunit fixture yet. Degree/Count 257-class categorical research probe cannot cover surveyed CP2051/knot2058; not universal production contract.

Recovered changes do not alter token slots, source maps or compilation. Existing integration checkpoint loads before deterministic new integer head attachment. Seven requested tests passed in10.31s. No prior GPU result inferred.

Final additional changes: selection.py enforces EDGE-only no-repeat in paired lists; test_pointer_selection.py covers repeated FACE. probe_pointer_pre500k.py defines fair P0/P1/P2 arms and persistent checkpoints. New scripts prepare real pairs, audit numeric/graph semantics, evaluate physical numeric errors, run zero-update paired GPU and bounded executor/free continuations, summarize record-level comparisons, and build delivery. Existing source/ snapshot in the worktree is refreshed to final corresponding files; the archive source/ is authoritative for the committed revision. No core geometry/data production rewrites.
