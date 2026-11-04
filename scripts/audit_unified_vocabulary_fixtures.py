"""Bounded codec/parser audit using compiled candidates only; no geometry reads."""
import argparse,gzip,json,importlib.util,sys
from pathlib import Path
sys.path.insert(0,'/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src')
from models.crs_pointercad.token_v1 import decode,validate_vocabulary,Reader,compile_record
from cadquery2crs.representation.parser_v03 import parse_program_v03,PointerTokenStreamV03
from cadquery2crs.representation.bindings_v02 import CausalBankV02,CausalBindingsV02,PointerBindingV02
from cadquery2crs.representation.ir import RefKind
from cadquery2crs.runtime import CandidateKey
from cadquery2crs.supervision.serialization_v05 import _decode

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--report-root',type=Path,required=True);ap.add_argument('--baseline-codec',type=Path,required=True);a=ap.parse_args();root=a.report_root
 spec=importlib.util.spec_from_file_location('previous_codec',a.baseline_codec);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 oldv=json.loads((root/'vocabulary-before.json').read_text());index={t:i for i,t in enumerate(oldv)}
 audit=json.loads((root/'corpus-audit.json').read_text());results=[]
 for name,meta in audit['fixtures'].items():
  p=json.loads(gzip.decompress((root/'fixtures'/name).read_bytes()));s=p['supervision'];v=s['vocabulary'];validate_vocabulary(v)
  result={'path':name,**meta}
  try:
   atoms,rows=decode(s['value_ids'],s['entity_refs'],v)
   back=old.decode([index[v[i]] for i in s['value_ids']],s['entity_refs'],oldv)
   assert (atoms,rows)==back
   banks=tuple(_decode(CausalBankV02,b,'bank') for b in s['candidate_banks']);targets={t['position']:t for t in s['pointer_targets']};pointers=[]
   for r in rows:
    t=targets[r['token_position']];key=r['key'];kind=RefKind(key['kind'])
    pointers.append(PointerBindingV02(t['execution_id'],t['snapshot_step'],t['action_index'],r['position'],kind,CandidateKey(kind,key['owner'],key['local_index']),t['target_index']))
   eid=banks[0].execution_id if banks else 'no-pointer-fixture'
   program=parse_program_v03(PointerTokenStreamV03(tuple(atoms)),bindings=CausalBindingsV02(eid,banks,tuple(pointers)))
   assert len(program.actions)==len(s['action_boundaries'])
   nurbs=[];reader=Reader([],[])
   # Inspect actual decoded NURBS production counts (all geometry remains in RAM).
   for i,t in enumerate(atoms):
    if t=='<nurbs>':nurbs.append({'degree':int(atoms[i+2]),'control_points':int(atoms[i+4])})
   result.update(success=True,actions=len(program.actions),pointers=len(rows),tokens=len(s['value_ids']),old_decode_exactly_equal=True,nurbs=nurbs)
  except Exception as e:result.update(success=False,error=repr(e))
  results.append(result);print(json.dumps({k:v for k,v in result.items() if k!='nurbs'}),flush=True)
 # Bounded original-certified B+ compilation must match a pure ID relabel too.
 original=json.loads(gzip.decompress(Path('tests/fixtures/pointer_v06_b3_17_action.json.gz').read_bytes()))
 before=old.compile_record(original);after=compile_record(original)
 assert [before['vocabulary'][i] for i in before['value_ids']]==[after['vocabulary'][i] for i in after['value_ids']]
 for k in before.keys()-{'format','value_ids','vocabulary'}:assert before[k]==after[k],k
 report={'records':len(results),'actions':sum(r.get('actions',0) for r in results),'failures':sum(not r['success'] for r in results),'source_compile_17_action_parity':True,'results':results,'geometry_replayed':False}
 (root/'bounded-decode.json').write_text(json.dumps(report,indent=2));assert not report['failures'],report['failures']
if __name__=='__main__':main()
