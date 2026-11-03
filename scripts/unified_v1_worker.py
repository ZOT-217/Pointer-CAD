"""Completed-sequence CAD protocol. No grammar decisions or legal-token masks."""
import json,sys
from unified_v1_cad import execute_completed
from pointer_v06_cad_worker import CadSession
from sketch_v22_occ import install_exact_knot_constructor
from unified_v1_topology import adjacent_face_keys

def main():
 install_exact_knot_constructor();session=CadSession()
 try:
  for line in sys.stdin:
   try:
    req=json.loads(line);op=req['op']
    if op=='initialize':result=session.initialize(req.get('prefix_crs'),req.get('prefix_actions'))
    elif op=='adjacent_faces':
     if req['action_index']!=session.state.step_index:raise ValueError('topology request snapshot mismatch')
     result=adjacent_face_keys(session.state,req['edge'])
    elif op=='commit':
     if session.finished:raise ValueError('program already complete')
     values=req['value_ids'];vocab=req['vocabulary'];final=bool(values and vocab[values[-1]]=='<em>')
     state,roots=execute_completed(values,req['entity_refs'],vocab,session.state,final=final)
     session.state=state;session.result_bodies=roots;session.finished=final
     result={'summary':session.summary(),'snapshot':session.snapshot(),'finished':final}
    elif op=='export':result=session.export(req['output'],partial=req.get('partial',False))
    elif op=='close':break
    else:raise ValueError('unknown worker operation')
    print(json.dumps({'ok':True,'result':result}),flush=True)
   except Exception as e:print(json.dumps({'ok':False,'error':repr(e)}),flush=True)
 finally:session.close()
if __name__=='__main__':main()
