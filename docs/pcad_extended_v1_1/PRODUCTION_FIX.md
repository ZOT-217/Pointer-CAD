# First production batch: minimal correction and isolated retry

The user stopped the eight jobs after repeated `TypeError:float(dict)` and `KeyError:normal` outcomes. The previous release smoke covered simple records and missed this surface representation. No stopped output, canonical input, WorldDatum adapter, vocabulary, pointer architecture or Native sampling algorithm is changed here.

## Causes and corrections

1. `FrozenState.candidates()` calls the existing `spatial()` transform on B-Rep geometry. A CRS `NurbsSurface.control_points` value is a U-by-V net, whereas the old transform treated every `control_points` value as a flat curve pole list. It tried to convert an entire row of point dictionaries to floats. The correction traverses both surface dimensions and applies the same `scale * (point - center)` to each pole. Weights, knots, degrees, periodicity flags and control-net shape are preserved. Curves retain their existing path. This supports existing B-Rep surface candidates; it adds no generated surface grammar.
2. The inspected `normal` failures select a CylinderSurface as Sketch reference. This is outside the existing planar PlaneChoice bank. Encoder now rejects it explicitly as `unsupported_variant:Sketch.nonplanar_reference:CylinderSurface` before reading a nonexistent normal. It does not fabricate a plane, widen the candidate bank or convert the selection to ResolvedGeometry. These records remain filtered under the locked design.

The regression checks rational surface evaluation under the affine transform, inverse round trip, source immutability, unchanged curve poles and nonplanar candidate exclusion. Fixed numeric domains and strict range rejection are unchanged, including floating-point endpoint overflow. Missing/multiple terminal Native filters remain unchanged.

## Focused evidence

See `evidence/production-fix/` for before tracebacks, after producer results, DataLoader checks and test output. Only five previously failed records plus the established test08219 regression were compiled; no corpus scan, full pilot, CRS replay, GPU run or ACP job was launched. Record selection used existing failed-result indexes and their frozen index offsets.

- **27 tests passed**, including the two new production regressions and all accepted v1.1 tests.
- Former `float(dict)` failures test00273 / test00561 / test00322: **3/3 retained, 62 actions**, 541 / 376 / 363 tokens, maximum candidate banks 740 / 211 / 1,876. Existing Native blocks transformed: 42 / 13 / 25; one final owner sampled per record by the unchanged producer path. Times: 13.76 / 10.99 / 82.54 seconds. These are bounded local timings, not ACP throughput forecasts.
- Former `normal` failures train07551 / test08564: **2/2 explicitly filtered** as nonplanar CylinderSurface Sketch references, without changing their source geometry.
- test08219: **retained, 2 actions**, with unchanged WORLD_DATUM/XY and global normalization.

**Decision: the two production issues are resolved within the locked design; an isolated manual retry is prepared.** All four retained records pass DataLoader and GeometryEncoder checks across 68 action/End snapshots and 1,423 finite Native arrays. The first additional DataLoader invocation was started before the final producer finished and failed on its absent `supervision.json`; its diagnostic is preserved locally. After producer completion the full check passed, with no data changes.

The before tracebacks identify the exact failing lines. Original full artifacts remain under `outputs/pcad_extended_v1_1/production-fix-01/`. The reused DataLoader checker is `evidence/release-final/verify_data.py`; it reads every snapshot including End, verifies pointer banks and sidecars, and runs GeometryEncoder on CPU.

## Manual retry

Do not reuse the old launcher without an explicit new destination: its default points at the stopped batch. Use the existing producer CLI below, once per 64-CPU ACP job, setting `PCAD_SHARD` to **0, 1, 2, 3, 4, 5, 6 or 7**. Mount primary AFS and the `l202500475` AOSS bucket at `/mnt/aoss`.

```bash
set -euo pipefail
cd /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1
PCAD_SHARD=0
printf -v PCAD_ID '%03d' "$PCAD_SHARD"
PCAD_RETRY_ROOT=/mnt/afs/L202500475/derived/pcad-extended-v1.1/retry-01
mkdir -p "$PCAD_RETRY_ROOT/logs"
exec bash scripts/run_pcad.sh -m scripts.pcad_shards produce \
  --manifest "configs/pcad_extended_v1_1/shards/shard-$PCAD_ID.jsonl" \
  --output "$PCAD_RETRY_ROOT/shards/$PCAD_ID" --workers 64 \
  > "$PCAD_RETRY_ROOT/logs/shard-$PCAD_ID-$(date -u +%Y%m%dT%H%M%S)-$$.log" 2>&1
```

After all eight retry shards actually finish, merge only this root:

```bash
scripts/run_pcad.sh -m scripts.pcad_shards merge \
  --manifests configs/pcad_extended_v1_1/shards \
  --shard-root /mnt/afs/L202500475/derived/pcad-extended-v1.1/retry-01/shards \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1.1/retry-01/final
```

The old batch stays untouched. Inspect retry error categories and retention before publication; the focused checks cannot guarantee absence of other rare corpus variants.
