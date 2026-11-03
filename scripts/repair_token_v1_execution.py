"""Five ambiguous source profile checks: decoded prefix to first produced body."""
import json
from repair_token_v1_geometry import *
from unified_v1_cad import execute_completed
from pointer_v06_cad_worker import empty_state

def main():
 install_exact_knot_constructor();results=[]
 names={'sketched_462e18a2_97518','sketched_462da47d_67785','cadevolve-100k-ae9cb8a296697fdaf5dc6a27','sample-60798','sample-57980'}
 for row in json.load(open(OUT/'cohort.json')):
  if row['identity'][1] not in names:continue
  result={'identity':row['identity'],'record_key':row['record_key'],'cohort':row['cohort']};state=empty_state()
  try:
   s=read_json(row['assets']['existing_bplus'])['supervision'];p=codec.compile_record(s)
   for b in p['action_boundaries']:
    state,_=execute_completed(p['value_ids'][b['start']:b['end']],p['entity_refs'][b['start']:b['end']],p['vocabulary'],state,final=b is p['action_boundaries'][-1])
    if state.context.bodies:break
   result.update(success=bool(state.context.bodies),committed_actions=len(state.sequence),bodies=[{'id':k,'valid':s.isValid(),'volume_mm3':s.Volume()} for k,s in state.context.bodies.items()])
  except Exception as e:result.update(success=False,committed_actions=len(state.sequence),error=repr(e))
  results.append(result);(OUT/'targeted-execution.json').write_text(json.dumps(results,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
