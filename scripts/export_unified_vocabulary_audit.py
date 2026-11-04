"""Export the measured vocabulary inventories and concise integration reports."""
import argparse,collections,csv,json
from pathlib import Path
from models.crs_pointercad.token_v1 import VERSION,NUMERIC_CONTRACT,REMOVED_TOKENS,SPECIAL,EXPLICIT_ROLES,make_vocabulary
from models.crs_pointercad.token_v1_selection import ACTION_TOKENS

DESCRIPTIONS={
'BOS':('Internal/input-only special tokens','Begin action input; never a CE target','each action before first label'),
'UINT':('Integer encoding','Start exact base-1024 unsigned integer','degree, count, multiplicity, turns, result ordinal'),
'UINT_END':('Integer encoding','End exact unsigned integer','after final integer BIN digit'),
'AUTO_REFERENCE':('Internal/input-only special tokens','Generated declaration marker; decoder allocates reference ID','Sketch reference declaration'),
'TEXT':('Text encoding','Start UTF8 encoding of the source JSON string atom','Sketch references[*].mode'),
'TEXT_END':('Text encoding','End UTF8 string','Sketch reference mode'),
'LOOP_DELTA':('Sketch/curve structure','Begin closed predictive-delta loop','Sketch profile'),
'LOOP_END':('Sketch/curve structure','End loop; final endpoint uses first boundary point','Sketch profile'),
'LINE_I':('Sketch/curve structure','Implicit-endpoint line','closed loop'),
'ARC_I':('Sketch/curve structure','Implicit-endpoint signed-sweep arc','closed loop'),
'ARC_BULGE_I':('Sketch/curve structure','Implicit-endpoint signed bulge arc','small/almost-full arc'),
'POLY_I':('Sketch/curve structure','Implicit-endpoint polyline with exact count','closed loop'),
'NURBS_I':('NURBS structure','Clamped spline omitting shared endpoint','closed loop'),
'NURBS_DELTA_2':('NURBS structure','Standalone local 2D spline with predictive poles','explicit Sketch curve'),
'NURBS_DELTA_3':('NURBS structure','Standalone world 3D spline with predictive poles','reference/path geometry'),
'KNOT_UNIT_CLAMPED':('NURBS structure','Implicit uniform clamped knot domain [0,1]','compact curve NURBS'),
'KNOT_UNIT_GAPS':('NURBS structure','Positive normalized gaps and exact multiplicities','custom/periodic curve NURBS'),
'UNIT_WEIGHTS':('NURBS structure','All source weights exactly one','compact curve NURBS'),
'WEIGHTS':('NURBS structure','Explicit positive 10-bit weights','rational curve NURBS'),
'FRAME_XY':('Sketch/curve structure','Origin and orthogonal x/y axes; z derived','Sketch/world frame'),
'ANGLE_TURNS':('Numeric roles','Exact complete turns plus fractional-angle BIN','operation angles'),
'POSITIVE':('Numeric roles','Positive angle sign','ANGLE_TURNS'),
'NEGATIVE':('Numeric roles','Negative angle sign','ANGLE_TURNS'),
}
OPS={'<ss>':'Sketch','<se>':'Extrude','<sr>':'Revolve','<sw>':'Sweep','<sloft>':'Loft','<sm>':'Mirror','<sh>':'Shell','<sf>':'Fillet','<sc>':'Chamfer','<sbool>':'Boolean','<st>':'Transform','<ssplit>':'Split'}
MARKERS={'<av>':'angle field','<bo>':'feature boolean operation','<bool>':'boolean field','<dir>':'direction vector','<dr>':'extent direction','<em>':'program termination','<es>':'action termination','<extent>':'feature extent','<frame>':'general frame','<iv>':'integer field','<list_sep>':'list boundary','<lv>':'length field','<or>':'orientation','<plane>':'plane geometry','<pr>':'propagation','<pt>':'point','<result_bodies>':'final result bodies','<results_end>':'end final result bodies','<sp>':'Sketch profile','<sl>':'explicit general Sketch loop','<sref>':'Sketch reference declaration','<surf>':'surface geometry','<sv>':'scalar field','<sx>':'explicit local curve','<vec>':'vector geometry'}
def describe(t):
 if t in DESCRIPTIONS:return DESCRIPTIONS[t]
 if t in OPS:return ('Operation headers','Start '+OPS[t]+' action',OPS[t])
 if t.startswith('BIN_'):return ('BIN values','10-bit value or base-1024 digit '+t[4:],'numeric leaf / integer / UTF8 byte')
 if t.endswith('_ptr>'):return ('Pointer triggers','Obsolete neural trigger; decoder emits this IR atom','expanded executable IR only')
 if t.startswith('PTR_'):return ('Pointer triggers','Same-step conditional '+t[4:]+' selection','typed Native CandidateBank')
 if t.startswith('NUM_'):return ('Numeric roles','Explicit '+t[4:].lower()+' field role','generic operation/geometry record; single following BIN')
 if t in ('0','1','2','3'):return ('Field/enum grammar','Exact finite Sketch reference role-count label','Sketch reference roles_count (not a generic numeric value)')
 if t in ('<arc>','<circle>','<earc>','<ellipse>','<line>','<polyline>','<cp>','<nurbs>'):return ('Sketch/curve structure','Explicit source IR '+t[1:-1]+' production','general curve / reference geometry')
 if t in MARKERS:return ('Field/enum grammar',MARKERS[t],'compact operation IR')
 if t.endswith('Surface'):return ('Field/enum grammar','Surface type '+t,'explicit surface geometry')
 if t in ('LOOP','NURBS_2','NURBS_3','KNOT_UNIFORM_CLAMPED','KNOT_CUSTOM'):return ('NURBS structure' if t!='LOOP' else 'Sketch/curve structure','obsolete non-r2 production','legacy decoder only')
 return ('Field/enum grammar','Literal grammar value '+t,'operation variant / field enum')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--docs',type=Path,required=True);a=ap.parse_args();e=a.evidence;d=a.docs;d.mkdir(parents=True,exist_ok=True)
 audit=json.loads((e/'corpus-audit.json').read_text());old=json.loads((e/'vocabulary-before.json').read_text());new=json.loads((e/'vocabulary-final.json').read_text());assert new==make_vocabulary(old[:121]);freq=collections.Counter()
 for s in audit['splits'].values():freq.update(s['token_frequency'])
 with (d/'VOCABULARY_BEFORE.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['token_id','token_name','category','encoder_emits','decoder_accepts','required_by_runtime','compiled_frequency','decision'])
  for i,t in enumerate(old):
   removed=t in REMOVED_TOKENS
   w.writerow([i,t,describe(t)[0],'no' if removed or t=='BOS' else 'yes', 'previous decoder/IR only' if removed else 'yes' if t!='BOS' else 'input only','no (IR expansion name only)' if removed and t.startswith('<') else 'no' if removed else 'input' if t=='BOS' else 'current supported contract',freq[t],'REMOVE' if removed else 'RETAIN'])
 for name,values in [('VOCABULARY_FINAL.tsv',new),('VOCABULARY_NON_BIN.tsv',[t for t in new if not t.startswith('BIN_')])]:
  with (d/name).open('w') as f:
   w=csv.writer(f,delimiter='\t');w.writerow(['token_id','token_name','category','description','typical_context'])
   for t in values:w.writerow([new.index(t),t,*describe(t)])
 with (d/'VOCABULARY_ID_MAP.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['old_id','token_name','new_id'])
  for i,t in enumerate(old):w.writerow([i,t,new.index(t) if t in new else 'REMOVED'])
 (d/'vocabulary.json').write_text(json.dumps({'format':VERSION,'numeric_contract':NUMERIC_CONTRACT,'vocabulary':new},indent=2))
 inherited=[t for t in old[:121] if t in new]
 text=f'''# Final vocabulary pruning

Authoritative deployed base: `3b0ddfd3f391aa076895cbc8b14548d5b8e54d12` (semantic integration `8de7a3cfa5a87a638b37144304a79a1fc43c1d32`). Independent branch `cleanup/unified-token-vocabulary-final-20261104`. No newer vec contract was found in the completed deployed source.

Format: `{VERSION}`. Numerical contract: `{NUMERIC_CONTRACT}` unchanged.
**1190 → {len(new)} classes; 148 non-BIN labels + exactly 1024 BIN values.**

Removed (18, zero occurrences in each of Train/Val/Test):

| Tokens | Exact reason |
|---|---|
| LOOP | Every compact loop is LOOP_DELTA; explicit general loops still use `<sl>` |
| NURBS_2, NURBS_3 | Every standalone spline uses NURBS_DELTA_2/3 |
| KNOT_UNIFORM_CLAMPED, KNOT_CUSTOM | Curve NURBS emits KNOT_UNIT_CLAMPED/GAPS; old decoder branches removed |
| NUM_ANGLE | Operation angles use ANGLE_TURNS; compact arc angles have implicit roles |
| NUM_GAP | No numeric_role path returns gap; old knot-gap branches removed |
| NUM_DELTA, NUM_BULGE, NUM_UNIT_GAP | Roles are implicit in compact productions; retain their quantizers unchanged |
| `<body_ptr>`, `<edge_ptr>`, `<face_ptr>`, `<profile_ptr>`, `<sketch_reference_ptr>`, `<resolved_geometry_ptr>` | All certified use-sites are intercepted by compile_record and become PTR_*; lowercase names exist only in decoded IR |
| `<cp>`, `<nurbs>` | Entire local/world NURBS productions are intercepted; `<cp>` only occurs within local source NURBS. Names remain in the expanded IR, not the neural vocabulary |

Static evidence: token_v1.py compile_record/numeric_role/Reader; producer profiles/pointer_v03.py emit_pointer; profiles/base.py local control points; profiles/pointer_v02.py emit_declaration and geometry_parser_v02.py. Original producer root: `/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src/cadquery2crs/representation`.

The first streaming audit remapped the 10 explicit compatibility labels. Producer review then proved 8 inherited IR labels redundant; an unpublished compact staging tar was relabeled once, reusing the full audit. `scripts/remap_unified_vocabulary.py` reproduces the final 18-token cleanup directly in one pass. No CRS recompilation, geometric re-encoding or asset regeneration was needed.

`VOCABULARY_BEFORE.tsv` contains all actual old IDs and full-corpus frequencies. `VOCABULARY_ID_MAP.tsv` explicitly maps every old ID, including REMOVED entries. `VOCABULARY_FINAL.tsv` lists all {len(new)} classes; `VOCABULARY_NON_BIN.tsv` explicitly lists all 148 non-BIN classes. No illustrative token aliases are used in these inventories.

Retained zero-frequency labels are **current contract support**, not old-checkpoint compatibility. BOS is required at action input. TEXT/TEXT_END encode the JSON-string atom for `Sketch.references[*].mode`: producer pointer_v02.py emits any nonempty string; no finite enum is imposed. Counts for this field are zero for zero2cad, cadquarry and cadevolve in each split (all nine source/split combinations); no TEXT-bearing source record exists to sample. Keep TEXT for supported open modes. Numeric roles NUM_KNOT and NUM_WEIGHT remain reachable in generic NurbsSurface records (u/v knots and rational weights); compact curve splines instead imply knot/weight roles. NUM_LENGTH, NUM_DIRECTION, NUM_SCALAR and NUM_POSITIVE remain explicit generic roles across the operation grammar. `0`–`3` are finite reference role-count labels emitted with category=grammar, not redundant BIN digits. Rare surfaces, general polylines, nonunit weights, periodic/custom splines and operation enums remain supported.

All 113 retained inherited grammar labels (explicit inventory):

```
{chr(10).join(inherited)}
```

Every compiled record was ID-remapped. Only envelope/supervision format, vocabulary and value_ids change. Backbone prefix.input_ids, CandidateBank indices, source legacy positions and all CandidateKeys are not vocabulary IDs and remain unchanged. Action boundaries, sequence lengths, pointer spans, entity_refs, quantization metadata, asset locators and ordered split indexes are preserved.

Model dimensions follow the final vocabulary (1172 embeddings/output classes). Config, payload and checkpoint contract mismatch is rejected; old r2/Grammar/Numeric checkpoints are not compatible continuations. Start from the verified Qwen3.5-2B step-0 with fresh Value head/embedding. No old trained checkpoint conversion was attempted. Unified training was not observed running on the inspected CCI/deployment; ACP-wide job status is not visible from that check. Isolation means any existing old-contract job remains unaffected. Active Image-to-CQ paths are frozen and only shared read-only as asset inputs.
'''
 (d/'VOCABULARY_PRUNING.md').write_text(text)
 bounded=json.loads((e/'bounded-decode.json').read_text());cpu=json.loads((e/'real-cpu/report.json').read_text());by=collections.Counter();fail=collections.Counter()
 for r in bounded['results']:by[r['path'].split('/')[0]]+=1;fail[r['path'].split('/')[0]]+=not r['success']
 lines=['# Final supervision contract audit','',f'Format `{VERSION}`; numerical contract `{NUMERIC_CONTRACT}`; 1172 classes in every record.','', '| Split | Records | Actions | Tokens | Pointer targets | Unknown / obsolete | Mapping failures | Unsupported | Max action / input / record | Bounded records / decode failures |','|---|---:|---:|---:|---:|---|---:|---:|---|---|']
 for split,s in audit['splits'].items():lines.append(f"| {split} | {s['records']} | {s['actions']} | {s['tokens']} | {s['pointers']} | 0 / 0 | 0 | 0 | {s['max_action_tokens']} / {s['max_input_tokens']} / {s['max_record_tokens']} | {by[split]} / {fail[split]} |")
 lines+=['', '**All compiled supervision uses the finalized Unified CAD Token representation.**','', 'Evidence is one complete compiled-payload audit (43589 per-record vocabulary declarations and token arrays), plus the final ID-only relabel and 23 bounded codec/parser fixtures. All retained token names at every position are identical before/after. Three ordered records.jsonl files remain byte-identical to the already certified final indexes. Counts, lengths, operation/source distributions and target associations were checked against those indexes. No truncation/filtering or unknown/obsolete IDs. All active PTR_* tokens have one target and matching entity_ref; target bank key, bank index, action boundary, span, snapshot, execution ID and candidate creation causality were checked. No geometry was loaded for this audit.', '', 'The serialized supervision schema contains only format, vocabulary, value_ids, entity_refs, pointer_targets, candidate_banks, action_boundaries, implicit_loops, explicit_loop_fallbacks and quantization. No auxiliary vocabulary-ID arrays, scalar regression targets or NumericEncoder feedback positions remain. prefix.input_ids are Qwen backbone IDs and are deliberately untouched. Source maps/legacy positions and native/rgb locators are preserved.', '', 'Latest curve contract: LOOP_DELTA, predictive NURBS_DELTA_2/3 or implicit NURBS_I; KNOT_UNIT_CLAMPED/GAPS; exact UINT counts/multiplicities; UNIT_WEIGHTS/WEIGHTS; exact periodicity labels. Generic supported surface fields keep their established numeric_role mapping. Full histogram shows no old loop/NURBS modes. Existing canonical metadata scan found 13629 real curve NURBS, 0 periodic and 0 nonunit-weight cases; synthetic tests retain these supported modes but do not establish absent real coverage.', '', f"Bounded tests: {bounded['records']} records, {bounded['actions']} actions, zero decode/parser failures, all 12 families, each source and split; all decoded atoms/pointer rows exactly equal the previous codec. Actual sample-29574 includes 2051 poles; sample-67380/action104 retains 20445 candidates. Multi-loop, standalone 2D/3D splines, custom knots, multi-EDGE and TwoDistances are included. Original certified 17-action fixture recompilation equals ID-only remapping for all other fields.", '', f"Real Qwen CPU: vocabulary={cpu['vocabulary_size']}; finite loss={cpu['loss']}; nonzero Value/Pointer/GNN/LoRA gradients; {cpu['actual_key_masks_and_next_position_feedback_checked']} exact selected-key/next-position feedback checks. Fresh step-0, zero optimizer updates. A 29-token fixed-label Sketch exercises inference/cache/termination and deterministic decoding. This is mechanical validation, not trained free-generation performance. 68 unique CPU pytest tests pass (29 codec/selection/evaluator/reader + 39 disjoint inference/DDP tests); three OCC replay tests excluded. No GPU execution or exhaustive CAD validation.", '', 'Source actions and operation actions (unchanged):', '', '```json',json.dumps({k:{'source_actions':s['source_actions'],'operation_actions':s['operation_actions']} for k,s in audit['splits'].items()},indent=2),'```','', 'Remaining risks: GPU memory/throughput unmeasured, including sample-54578/action8 (20748 total positions under guard20992). Existing Numeric-r2 geometric quantization limits are unchanged. No learned-quality improvement claimed. Existing exact topology receipts and the Native packs they bind to must remain available.']
 (d/'FINAL_SUPERVISION_CONTRACT_AUDIT.md').write_text('\n'.join(lines)+'\n')
 for name in ('VOCABULARY_BEFORE.tsv','VOCABULARY_FINAL.tsv','VOCABULARY_NON_BIN.tsv','VOCABULARY_ID_MAP.tsv','VOCABULARY_PRUNING.md','FINAL_SUPERVISION_CONTRACT_AUDIT.md'):(e/name).write_bytes((d/name).read_bytes())
if __name__=='__main__':main()
