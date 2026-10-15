# Certified Pointer v0.5 learning diagnosis

## Scope and provenance

The fixed set is the immutable 32-record B3 release `pointer-v05-certified-32-20261015`
(manifest SHA256 `7d0c1eb13c82e90a75249a4f0835d3b46117dcc23eaf2c594e545493768def69`).
It contains 255 actions and 1,079 independently certified single-positive Pointer targets.
The Qwen/UV-Net model, images, Native banks, target identities, seed `20261014`, learning
rate `1e-4`, accumulation 8, and eight-pass budget were held fixed. E1 trained all 255
actions; E2 omitted only `sample-00212` action 4. Both began with identical trainable
digest `c0c77b7664a664d4a049b06c6b51f0e462f7d928267f207dca3277a73fa0e4c5`.
Each completed 256 optimizer steps and a step-256 checkpoint. The previously accepted
BCE checkpoint is an historical comparison, not the starting point for either CE run.

Training and evaluator logs are in `outputs/pointer-v05-ce-full-32-20261015/`,
`outputs/pointer-v05-ce-without-444-20261015/`, and
`outputs/pointer-v05-pointer-ce-diagnosis-20261015/`. The fixed result is
`fixed-all-four.json`; the targeted EDGE result is `ordinary-edge-probe.json`.
The evaluator scores every checkpoint on the same 255 actions, including the
action E2 did not train on. Its action-level target counts are exactly 7,900
grammar, 1,079 Pointer, 194 parameter scalar, 2,483 geometry scalar and 1,074
structured numeric components. E2's training count per pass is 7,450 grammar,
635 Pointer, 193 parameter scalar, 2,483 geometry scalar and 1,074 structured
components.

## The 444-EDGE Chamfer action

`sample-00212` action 4 is `EqualDistanceChamferType`, distance `0.001` metre,
with `TangentChain` propagation. Its 444 distinct `input_entities.edges[i]`
SelectionUses point into one 456-row pre-action EDGE bank. It is an ordered
list in the current CRS/action contract, with no EDGE/FACE pairings. The A-line
recording path retains the observed physical edge order through CadQuery
execution and CRS serialization (Phase A1b order-preservation audit). That
evidence does not establish permutation invariance of the geometric result.

Pointer markers occupy 444 distinct positions; each teacher feedback starts
after its own marker and before the next prediction. Changing the first teacher
index leaves slot 0 logits unchanged and changes later logits. At the BCE
checkpoint, the maximum logit deltas at slots 0, 1, 100 and 443 were
`[0, 0.596, 0.019, 0.004]`. This verifies causal feedback, but its effect
decays across the long sequence. Median cumulative feedback norm before a
slot is `10,383`, versus `0.829` for a marker token embedding; median cosine
between adjacent pointer hidden states is `0.999983`.

The legacy objective takes mean BCE over each 456-candidate bank, then mean
over slots and actions. For one positive, the positive logit gradient is
diluted by the 456 bank entries. The BCE checkpoint has mean Chamfer BCE
`0.01750` per slot while mean categorical CE is `6.22655`, top-1 is `0/444`,
MRR is `0.01088`, and mean positive-minus-hardest-negative margin is `-1.440`.
The low BCE therefore does not imply a correctly ranked positive. v0.5 CE
uses the exact valid execution-local bank and keeps the legacy BCE default;
genuine multi-positive slots retain BCE.

## Controlled learning curves

The following are online, teacher-forced training measurements. Losses are
per-action means, so BCE and CE absolute magnitudes are different objectives.

| Run | Pass 1 Pointer loss | Pass 8 Pointer loss | Pass 1 top-1 | Pass 8 top-1 | Pass 8 grammar accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical BCE, 1,079 slots | 0.427 | 0.178 | 14.6% | 20.6% | 78.4% |
| E1 CE, 1,079 slots | 1.288 | 0.639 | 15.7% | 25.8% | 78.8% |
| E2 CE, 635 trained slots | 1.269 | 0.638 | 27.2% | 43.3% | 76.6% |

On E1's same 635 non-outlier slots, online top-1 went from 26.5% to 43.6%.
Its outlier stayed at `1/444` on each pass. E2's 43.3% is therefore not a
clear improvement over E1 outside the outlier.

## Fixed-checkpoint ranking

The fixed evaluator uses identical action order, teacher-forced causal inputs,
image preprocessing and certified banks for all checkpoints. Counts are exact
top-1 hits; MRR and margin are means over slots. Bank-size 1 targets (55) are
trivial top-1 hits and are included in the overall column.

| Checkpoint | All 1,079 top-1 | All MRR | Non-outlier 635 top-1 | Outlier 444 top-1 | Outlier MRR | Outlier margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 115 (10.7%) | 0.190 | 115 (18.1%) | 0 | 0.0122 | -1.322 |
| BCE final | 177 (16.4%) | 0.237 | 177 (27.9%) | 0 | 0.0109 | -1.440 |
| E1 CE final | 206 (19.1%) | 0.258 | 204 (32.1%) | 2 | 0.0179 | -1.785 |
| E2 CE final | 214 (19.8%) | 0.264 | 213 (33.5%) | 1 | 0.0163 | -2.162 |

The BCE run's 20.6% online accuracy must not be compared as though it were a
fixed-set checkpoint score; its fixed score is 16.4%. CE yields a modest
fixed-set gain outside the outlier. It does not solve the large ordered list.

| Kind | Slots | BCE top-1 | E1 top-1 | E2 top-1 | BCE / E1 / E2 MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BODY | 103 | 72 | 97 | 96 | .834 / .962 / .960 |
| EDGE | 749 | 25 | 21 | 25 | .074 / .078 / .084 |
| FACE | 25 | 4 | 2 | 4 | .348 / .273 / .293 |
| PROFILE | 176 | 56 | 62 | 65 | .467 / .502 / .512 |
| RESOLVED_GEOMETRY | 1 | 1 | 1 | 1 | 1 / 1 / 1 |
| SKETCH_REFERENCE | 25 | 19 | 23 | 23 | .873 / .953 / .953 |

Outside the 444-slot action, EDGE top-1 is BCE `25/305`, E1 `19/305`, E2
`24/305`. By bank size, BCE / E1 / E2 top-1 is `94/120/123` of 186 for
2-8 rows, `20/18/21` of 142 for 9-32, `7/10/12` of 165 for 33-128,
`1/3/3` of 530 for 129-512, and `0/0/0` for the single >512-row target.
For multi-entity lists of at least 16 selections, the counts are `5/7/8`
of 673, with MRR `.040/.048/.048`. For the 444-slot action alone, CE-full
raises MRR but makes the mean hardest-negative margin worse; its mean positive
softmax probability is only `0.00234`, near uniform `1/456 = 0.00219`.

## Ordinary EDGE probe and gradients

`sample-07997` action 3 is a 24-distinct-EDGE Chamfer list in a 36-row
certified bank. At the E1 checkpoint, pairwise candidate-embedding cosine
has median `0.368` and 90th percentile `0.529`; candidate rows are not
collapsed. Score standard deviation across the bank has median `1.008`.
Adjacent normalized query cosine has median `0.9946`, and selected-candidate
query cosine has median `0.0212`. The action gets only `2/24` top-1 under E1.
Changing slot 0's teacher index changes its own logits by `0` and slot 1 by
`2.164`, verifying causal teacher feedback. Median accumulated feedback norm
before a slot is `573` versus marker embedding norm `0.829`. The learned EDGE
temperature stays near its initialized `14.29` (E1 `14.28`).

The logged pre-clipping optimizer-step gradients are nonzero for pointer
queries, temperature, feedback projection and Native edge encoding. For E1
step 160, their L1 sums are respectively `824.1`, `0.081`, `227.4` and
`98.5` (edge fuse). Global gradient clipping follows this report, so these
numbers establish flow, not effective update size. E1 peak allocated CUDA
memory was 23.53 GiB; E2 was 23.53 GiB. E1 ran about 2,152 seconds including
one slow first-epoch load; E2 ran about 1,242 seconds.

## Decision

Masked categorical CE is the better specified v0.5 objective for an
independently certified single-positive Pointer slot, and the focused tests
verify the legacy BCE pathway stays the default for v0.4 and for genuine
multi-positive slots. The eight-pass evidence does not establish CE as a
complete learning solution: ordinary EDGE ranks remain poor, and the 444-edge
action is almost uniform. Keep CE available for v0.5 experiments, preserve
the certified ordered labels, and do not change the model or supervision
release based on this comparison alone.

**Larger baseline training: NO-GO.** The next bounded investigation should
isolate how cumulative teacher feedback affects query discrimination on
ordinary and long EDGE lists, while retaining exact certified banks and
causal masks. A set objective or permutation-invariant metric requires
separate geometric evidence that this Chamfer branch is order-independent.
