Pointer research is based on `a06c122` in a separate primary-CCI worktree. Session 1 owns Qwen3.5 integration; no independent loader or environment change was made here.

The runner `scripts/probe_pointer_pre500k.py` accepts `--factory module:function --initialization PATH`. The factory receives `(args, device)` and returns a dict containing:

- `model`: integrated `CRSExpandedPointerCAD`, initialized from the agreed task-head/Native/LoRA state.
- `processor`: the matching eight-view processor.
- `grammar`: atom-to-class mapping for the existing 121-label v0.6 grammar (before Sketch v2.1 remapping).
- `metadata`: `model_family="Qwen3.5-2B"`, immutable `initialization_id`, `code_commit`; include runtime/dependency versions and exact weight path.

This is a proposed adapter contract, not a delivered Session 1 API. Confirm its implementation against Session 1's actual interface after that commit arrives. The runner refuses legacy-backbone optimizer updates. Its Qwen3.5 execution is unverified until the adapter and smoke test exist.

The model must support the established collator, visual encoding, Native banks, `forward_ragged`, and pointer KV decoding. All arms reset trainable tensors **and buffers**, use new AdamW state, identical action schedules, and a separate CPU generator for teacher ordering so shuffling does not consume dropout RNG. G0 reuses P1. G1/G2 use P1 CE and residual scales 0.1/0.01. The initial schedule is 50 × 7 = **350 effective updates**, four actions/update; this is shared-program allocation, not 1,000 updates/arm. Any extension requires held-out evidence and accounting against Sketch's remaining budget.

The frozen research cohort has 174 train actions, 65 held-out actions, and nine stress actions (one stress action is also in held-out). Train/held-out/stress records are disjoint from train at identity and physical group level. Three-source coverage, long lists, single-pointer controls and large-bank strata are recorded in the manifest. This is an enriched diagnostic cohort, not a representative population benchmark. There are five new canonical stress records plus four historical cases. No Test split was read.

Use a fresh output directory and the verified Session 1 Python path; capture complete stdout/stderr. Example after the factory exists:

```bash
# Set QWEN35_PYTHON and POINTER_FACTORY to Session 1's delivered values.
RUN=/mnt/afs/L202500475/experiments/pointer-pre500k-20261102/qwen35-controlled-01
mkdir -p "$RUN"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. "$QWEN35_PYTHON" -u scripts/probe_pointer_pre500k.py \
  --factory "$POINTER_FACTORY" --initialization "$POINTER_INITIALIZATION" \
  --cohort /mnt/afs/L202500475/experiments/pointer-pre500k-20261102/cohort \
  --output "$RUN" --updates 50 --actions-per-update 4 \
  > "$RUN/console.log" 2>&1
```

This command is intentionally not represented as currently runnable. No ACP job was submitted. Native V2, certified overlays and production experiments were reused unchanged.

L4/L5 integration with Sketch v2.1 must preserve `record_key`, physical `group_key`, original split, execution ID, snapshot step, operation, role, list identity, ordered/set/paired semantics, uniqueness, unit ID, subposition, CandidateKey, owner version and exact bank order. Rebind prediction and post-span feedback positions after Sketch rewriting; never carry a stale verified target-position digest. An EDGE/FACE pair retains one unit identity and distinct component identities; Boolean target/tool roles remain separate. Unknown roles retain their order and historical eligibility.

A uniform preprocessing order is not required: random ordering is online within certified unordered singleton units. Loss objective and GNN residual scale belong in checkpoint metadata. Do not change grammar for `ALL_EDGES_OF_BODY` in this sprint. If later approved, it needs an explicit selector, a chosen historical-or-active owner version, exact expansion to that snapshot's CandidateKeys, executor equivalence, compiler supervision and fresh position proofs. Actual Qwen token savings depend on that grammar/serialization. One coordinated L4/L5 compilation belongs to the integration session after these interfaces agree.
