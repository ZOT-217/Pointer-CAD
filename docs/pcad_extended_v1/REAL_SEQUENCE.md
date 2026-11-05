# Real encoded sequence

Zero2CAD validation sample 02118: Sketch → Extrude → Chamfer → Terminal. This is a compiled example from the bounded successful execution pilot. Numeric integers below are the shared bin index q (the model class is label_count+q). Candidate keys are separate bindings, not generated text.

## Sketch

```text
<ss> <pd> <plane> 0 0 448 512 512 1023 1023 512 512 <zp> 0 0 0 1023 <sp> <sl> <ln> 0 0 <ln> 1023 0 <ln> 1023 128 <ln> 128 128 <ln> 128 1023 <ln> 0 1023 <end> <end> <end> <end> <es>
```


## ExtrudeFeature

```text
<se> <pe> <end> <new> <base> <one> <dist> 128 <pos> <es>
```

- Token position 1: parser slot `PROFILE`, selected `{'kind': 'PROFILE', 'owner': 'profile_000001', 'local_index': 0}`.

## ChamferFeature

```text
<sc> <eq> 13 <pe> <pe> <pe> <pe> <pe> <pe> <pe> <pe> <pe> <pe> <pe> <pe> <end> <es>
```

- Token position 3: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 4, 'owner': 'body_000001'}`.
- Token position 4: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 15, 'owner': 'body_000001'}`.
- Token position 5: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 13, 'owner': 'body_000001'}`.
- Token position 6: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 11, 'owner': 'body_000001'}`.
- Token position 7: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 17, 'owner': 'body_000001'}`.
- Token position 8: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 16, 'owner': 'body_000001'}`.
- Token position 9: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 3, 'owner': 'body_000001'}`.
- Token position 10: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 5, 'owner': 'body_000001'}`.
- Token position 11: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 6, 'owner': 'body_000001'}`.
- Token position 12: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 7, 'owner': 'body_000001'}`.
- Token position 13: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 14, 'owner': 'body_000001'}`.
- Token position 14: parser slot `EDGE`, selected `{'kind': 'EDGE', 'local_index': 12, 'owner': 'body_000001'}`.

## Terminal

```text
<res> <pe> <end> <em>
```

- Token position 1: parser slot `RESULT_BODY`, selected `{'kind': 'BODY', 'owner': 'body_000002', 'local_index': 0}`.

The complete value IDs, pointer events and deterministic normalization metadata are in [token-example.json](evidence/token-example.json). The final `<pe>` selects `body_000002`; it does not mean all active Bodies. The separate historical-terminal check explicitly selected both Body 1 and Body 2.

The current `pointer_values` lane has one entry per first-head token: `<na>` at every non-`<pe>` position and the selected CandidateKey at each `<pe>`. See the JSON example for the complete aligned lanes.
