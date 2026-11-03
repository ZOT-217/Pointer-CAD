# Unified Token v1 Pointer selection contract

Implementation contract: `unified-pointer-list-v1`. Base HEAD:
`274d22c2359741b179dbf8210605e107facaf4a5` (contains `77e70ba6341e`).
Repair branch: `repair/unified-token-pointer-20261104`.

`TokenSelection` observes consumed v1 labels and selected canonical CandidateKeys.
The same observer runs in `action_loss` and `generate_action`. Each action gets a
new state. A non-pointer field label closes its active list; Boolean `<list_sep>`
starts a separate tool list. `<es>`/`<em>` clear action history. Scope contains
action identity, list identity, component and kind. Candidate indices are only
used to gather embeddings; membership is always by CandidateKey. Banks are never
filtered, reordered or truncated: illegal logits become negative infinity.

## Operation and field rules

| Generated operation / field | No-repeat | Topology rule |
|---|---|---|
| Fillet `<sf>` / `edges` | EDGE keys distinct until radius field | None |
| EqualDistance Chamfer / `input_entities.edges` | EDGE keys distinct until distance field | No FACE required |
| TwoDistances Chamfer / `input_entities.edge_sides[i].edge` | EDGE keys distinct across this list | Next pointer must be FACE |
| TwoDistances / `edge_sides[i].distance_one_face` | FACE can repeat for different EDGE units | Exactly incident to this unit's selected EDGE; two distinct incident faces required by CRS manifold contract |
| Boolean / `target_bodies` | BODY keys distinct in target list | None |
| Boolean / `tool_bodies` | BODY keys distinct in tool list | Independent of targets, even if a key appeared there |
| Ordinary single pointers; ordered profiles, sections, paths, axes, references | No new uniqueness rule | Existing behavior |
| Other BODY/FACE list fields (Mirror, Shell, Transform, participants) | No inferred uniqueness rule | Not added to this repair's allowlist |

The EDGE rules follow CRS Fillet/Chamfer duplicate-seed validation. The Boolean
rule retains the prior Pointer A contract; CRS `body_ref_list` itself only checks
type/reference validity. It is intentionally list-local. Other body lists are not
silently assigned new set semantics. The complete reused cohort has no legitimate
GT target removed by these rules.

Source contract inspected:
`cadquery2crs-b3-v06-crs-byte-identity-20261021/src/cadquery2crs/representation/parser_v03.py`
(`typed_list`, `chamfer`), inherited `parser_v02.py` (`fillet`, `boolean_action`),
and CRS `features/chamfer.py` (`_validate_edge_sides`,
`_require_incident_manifold_pair`). The parser recognizes only EqualDistance and
TwoDistances Chamfer variants; they are not treated identically.

## Causality, termination and objective

Teacher masks are built before observing the current GT key. In generation,
the chosen key is observed after argmax over the legal bank. No future GT set,
owner, cardinality or FACE is passed to eligibility. Target positions are traversed
in token order, independently of their storage order in the source target array.

Label/Value prediction remains unchanged. No-repeat never emits or masks a list
terminator. If the model chooses another Pointer after exhausting a unique bank,
generation raises an explicit error instead of repeating, truncating or forcing
termination. The old and new logits for non-pointer labels are unaffected by the
legal-set mask. A different entity prediction can naturally change later hidden
states through the existing causal feedback.

Pointer loss remains single-target categorical CE. Defaults are no-repeat ON,
remaining-set OFF, random-order OFF, GNN ON at scale 0.1, enriched feedback ON.
No new heads, parameters, GNN architecture, numerical representation or backbone
are introduced. `pointer_no_repeat` records this required v1 behavior; toggling
legacy A/A+ switches is not an alternative v1 selection policy.

## Exact EDGE–FACE incidence

Known Native adjacency maps `PreparedBRep.edge_keys` to `face_keys` via stored
`face_adjacency`, never by unrelated CandidateBank row indices. FACE eligibility
is computed from the already observed EDGE in the same pair. Both incident keys
must exist in the conditional FACE bank. Empty, missing, nonmanifold or mismatched
topology fails explicitly. Known adjacency is never widened.

The Native producer deduplicates graph edges by adjacent FACE pair. A second
manifold edge sharing that pair can therefore have a loose row. It is incorrect
to infer that every loose row is nonmanifold, or to allow every same-owner FACE.

For unknown incidence, `topology_resolver(selected_edge_key)` may return exact
committed-prefix FACE keys. Both training and generation call it with only the
previously selected EDGE. `scripts/unified_v1_topology.py` uses the selected runtime
candidate's OCC kernel entity, its owner body, `ancestors(..., 'Face')`, and unique
`isSame` joins to source FACE CandidateKeys. No distance, embedding similarity,
future selection or nearest-FACE fallback is involved. Results are cached within
the action. Boundary/nonmanifold edges remain explicit failures.

Live inference wires this callback to the CAD worker's `adjacent_faces` request;
the worker verifies the action index. Training accepts a read-only exact-incidence
receipt bound to the source execution ID, action, record identity and Native pack
hash. The receipt builder reconstructs only the requested prefix, verifies full
EDGE/FACE key-to-geometry equality with the certified source, and queries its loose
edges. It does not regenerate Native arrays or modify existing assets. The
sample-08257/action15 receipt resolves the legitimate missing GT edge; 11 other
loose edges in that prefix are nonmanifold and remain unavailable for pairing.

## Scoring and feedback

Existing `candidate_view` adds GNN context to Native/owner embeddings. For v1,
`feedback_for` projects that same scoring embedding, preserving owner contribution
that the previous raw-feedback compatibility path stripped. Old non-v1 callers
retain their historical behavior. EDGE and FACE share the existing typed feedback
projections; training shifts feedback once to the next input and inference uses
the same method. Loose rows retain Native/owner feedback without a fabricated
graph contribution. CPU tests establish GNN gradients through scoring and feedback;
they do not establish a learning benefit.

## Integration

Cherry-pick the repair commit onto the exact base, or apply the packaged patch.
Do not replace whole files over another evolving worktree. No recompile or token
position changes are required: roles come from existing emitted labels, and old
certified CandidateKey associations remain authoritative. Saved checkpoints record
the selection contract and owner-feedback policy. Existing v1 weights remain
tensor compatible and load with the repaired policy; this changes behavior and is
not a bit-identical training continuation. Old Grammar/Numeric checkpoints remain
architecture incompatible.

For training records needing loose-edge topology, prepare only the necessary
receipt, then set `pointer_topology_root` in the existing trainer JSON. The
`CompiledActions` loader attaches the verified prefix resolver to the action state.
Missing receipts do not enable a fallback; a paired loose EDGE will fail clearly.
No global receipt production or training is authorized by this handoff.

```bash
PYTHONPATH="$PWD/scripts:$PWD" /root/miniconda/envs/cadquery2crs/bin/python \
  scripts/prepare_unified_pointer_topology.py \
  --selection /path/to/existing/selection.json --sample sample-08257 --action 15 \
  --output-root /path/to/distinct/topology

CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh -m pytest -q \
  tests/test_token_v1.py tests/test_token_v1_selection.py \
  tests/test_pointer_selection.py tests/test_pointer_topology.py

CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh scripts/audit_unified_pointer.py \
  --output /path/to/new/audit --topology-root /path/to/distinct/topology
```

For custom training callers, pass the same prefix-only resolver explicitly as
`action_loss(..., topology_resolver=resolver)`. `generate_action` accepts the same
argument; the standard inference CLI supplies the live worker resolver automatically.
Do not construct receipts from GT EDGE–FACE target pairs.
