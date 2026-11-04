# Canonical TwoDistances topology coverage

The metadata-only scan read all 43,589 canonical Mixed500K-v3 CRS records and
opened Native state/view blocks only for TwoDistances Chamfer prefixes. It found
23 relevant actions in 23 records, containing 166 selected EDGE–FACE pairs.
Native `face_adjacency` covers 165 selected EDGE occurrences. Every selected FACE
in those covered pairs is exactly adjacent. No nearest-FACE, owner-only, GT FACE
inference, Native regeneration, or global OCC replay was used.

Only `zero2cad100k-train/sample-08257`, action 15, requires exact committed-prefix
resolution. Its EDGE key is `(EDGE, body_000009, 14)`; exact adjacent FACE keys
are `(FACE, body_000009, 0)` and `(FACE, body_000009, 9)`. The existing Pointer
repair receipt is sufficient. It was reused only after comparing record identity,
execution ID, original CRS SHA256 and immutable Native pack SHA256 against the
canonical row. Its independent OCC ancestor/isSame construction predates this
integration and never used the GT FACE as adjacency evidence.

The receipt contains two resolved loose EDGE incidences and eleven explicitly
unresolved/nonmanifold loose edges. The one missing selected EDGE is resolved;
the GT FACE was checked against the independently established result afterwards.
All 166 selected pairs are covered by Native plus the bound receipt. Other loose
or nonmanifold candidates are not silently made eligible.

Receipts ship beside the single final supervision directory under `topology/`.
Both production and Validation configurations name this root. `CompiledActions`
checks record identity and Native pack binding, and `receipt_resolver` checks the
execution and action. Training uses previous GT keys; live inference queries
only its selected predicted EDGE against committed execution state.

Offline Validation's predicted-prefix/free-action metrics use Native plus these
receipts and count missing adjacency explicitly. Live CAD inference additionally
has the exact on-demand resolver. The small evaluation subset does not silently
replay arbitrary prefixes or widen adjacency to hide unavailable evidence.

Reproduction:

```
scripts/run_unified.sh scripts/audit_unified_final_metadata.py --output /path/to/metadata
scripts/run_unified.sh scripts/prepare_unified_final_topology.py \
  --metadata /path/to/metadata --output /path/to/final-supervision/topology \
  --reuse-root /mnt/afs/L202500475/experiments/unified-token-pointer-20261104/topology
```

The builder replays only an affected prefix if no matching reusable receipt is
available. It verifies full EDGE/FACE key-to-geometry equality with certified
Native state before producing exact incidence. No dataset membership changes.
