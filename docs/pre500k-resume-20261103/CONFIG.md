# Actual configuration
Backbone Qwen3.5-2B; immutable unified step0 initialization ID pre500k-a8843bcf99455af68fb9d8cb.
N1/T1, shared vertices sketch-v2.1, length feedback0.05m/target0.1m. Numeric run uses knot asinh/10 inverse10*sinh, weight log/exp, integer257 classes (research only; no production approval).
Pointer P0 A/CE/raw/GNN OFF; P1 A/CE/graph-enriched/GNN ON; P2 A/remaining-set-softmax/graph-enriched/GNN ON. Scale0.1, full banks, teacher shuffle OFF.
AdamW lr1e-4/default betas0.9,0.999/default eps1e-8/default decay0.01; clipping1; four actions/update Pointer, one selected action/update Numeric.
Actual updates: Numeric60; P0/P1/P2 each100; separate earlier paired smoke1+4; corrected paired zero.
JSON configs/ preserve declarative and actual model settings. Numeric and Pointer checkpoints were trained separately and not merged.
Generation: full-prefix numeric reference, cache OFF, one action/256 atoms/120s bound. Long-history setup can consume this bound.
Data staging untouched; v3 not confirmed published. Final production config not approved.
