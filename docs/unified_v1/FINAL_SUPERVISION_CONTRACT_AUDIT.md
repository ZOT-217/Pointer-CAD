# Final supervision contract audit

Format `unified-cad-10bit-v1-numeric-r2-vocab-r3`; numerical contract `unified-cad-10bit-v1-numeric-r2`; 1172 classes in every record.

| Split | Records | Actions | Tokens | Pointer targets | Unknown / obsolete | Mapping failures | Unsupported | Max action / input / record | Bounded records / decode failures |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| train | 41285 | 500018 | 14700000 | 915174 | 0 / 0 | 0 | 0 | 20175 / 20748 / 25119 | 17 / 0 |
| val | 768 | 13811 | 372343 | 22735 | 0 / 0 | 0 | 0 | 1995 / 2568 / 3345 | 3 / 0 |
| test | 1536 | 27050 | 723565 | 45861 | 0 / 0 | 0 | 0 | 5416 / 5989 / 5731 | 3 / 0 |

**All compiled supervision uses the finalized Unified CAD Token representation.**

Evidence is one complete compiled-payload audit (43589 per-record vocabulary declarations and token arrays), plus the final ID-only relabel and 23 bounded codec/parser fixtures. All retained token names at every position are identical before/after. Three ordered records.jsonl files remain byte-identical to the already certified final indexes. Counts, lengths, operation/source distributions and target associations were checked against those indexes. No truncation/filtering or unknown/obsolete IDs. All active PTR_* tokens have one target and matching entity_ref; target bank key, bank index, action boundary, span, snapshot, execution ID and candidate creation causality were checked. No geometry was loaded for this audit.

The serialized supervision schema contains only format, vocabulary, value_ids, entity_refs, pointer_targets, candidate_banks, action_boundaries, implicit_loops, explicit_loop_fallbacks and quantization. No auxiliary vocabulary-ID arrays, scalar regression targets or NumericEncoder feedback positions remain. prefix.input_ids are Qwen backbone IDs and are deliberately untouched. Source maps/legacy positions and native/rgb locators are preserved.

Latest curve contract: LOOP_DELTA, predictive NURBS_DELTA_2/3 or implicit NURBS_I; KNOT_UNIT_CLAMPED/GAPS; exact UINT counts/multiplicities; UNIT_WEIGHTS/WEIGHTS; exact periodicity labels. Generic supported surface fields keep their established numeric_role mapping. Full histogram shows no old loop/NURBS modes. Existing canonical metadata scan found 13629 real curve NURBS, 0 periodic and 0 nonunit-weight cases; synthetic tests retain these supported modes but do not establish absent real coverage.

Bounded tests: 23 records, 404 actions, zero decode/parser failures, all 12 families, each source and split; all decoded atoms/pointer rows exactly equal the previous codec. Actual sample-29574 includes 2051 poles; sample-67380/action104 retains 20445 candidates. Multi-loop, standalone 2D/3D splines, custom knots, multi-EDGE and TwoDistances are included. Original certified 17-action fixture recompilation equals ID-only remapping for all other fields.

Real Qwen CPU: vocabulary=1172; finite loss=11.450454711914062; nonzero Value/Pointer/GNN/LoRA gradients; 4 exact selected-key/next-position feedback checks. Fresh step-0, zero optimizer updates. A 29-token fixed-label Sketch exercises inference/cache/termination and deterministic decoding. This is mechanical validation, not trained free-generation performance. 68 unique CPU pytest tests pass (29 codec/selection/evaluator/reader + 39 disjoint inference/DDP tests); three OCC replay tests excluded. No GPU execution or exhaustive CAD validation.

Source actions and operation actions (unchanged):

```json
{
  "train": {
    "source_actions": {
      "zero2cad": 166681,
      "cadquarry": 166669,
      "cadevolve": 166668
    },
    "operation_actions": {
      "BooleanFeature": 86162,
      "ChamferFeature": 11163,
      "ExtrudeFeature": 91650,
      "FilletFeature": 13960,
      "RevolveFeature": 69245,
      "Sketch": 181670,
      "TransformFeature": 22849,
      "ShellFeature": 7493,
      "SweepFeature": 8507,
      "SplitFeature": 857,
      "LoftFeature": 5509,
      "MirrorFeature": 953
    }
  },
  "val": {
    "source_actions": {
      "zero2cad": 5502,
      "cadquarry": 2680,
      "cadevolve": 5629
    },
    "operation_actions": {
      "BooleanFeature": 2703,
      "ChamferFeature": 240,
      "ExtrudeFeature": 2765,
      "RevolveFeature": 1988,
      "Sketch": 4918,
      "TransformFeature": 733,
      "FilletFeature": 297,
      "ShellFeature": 62,
      "SweepFeature": 40,
      "LoftFeature": 55,
      "SplitFeature": 3,
      "MirrorFeature": 7
    }
  },
  "test": {
    "source_actions": {
      "zero2cad": 10817,
      "cadquarry": 5129,
      "cadevolve": 11104
    },
    "operation_actions": {
      "BooleanFeature": 5238,
      "ChamferFeature": 488,
      "RevolveFeature": 3618,
      "Sketch": 9621,
      "ExtrudeFeature": 5597,
      "TransformFeature": 1515,
      "FilletFeature": 615,
      "MirrorFeature": 16,
      "ShellFeature": 117,
      "SweepFeature": 77,
      "LoftFeature": 146,
      "SplitFeature": 2
    }
  }
}
```

Remaining risks: GPU memory/throughput unmeasured, including sample-54578/action8 (20748 total positions under guard20992). Existing Numeric-r2 geometric quantization limits are unchanged. No learned-quality improvement claimed. Existing exact topology receipts and the Native packs they bind to must remain available.
