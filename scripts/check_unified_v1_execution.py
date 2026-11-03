"""Targeted Split fix, decoded Sketch faces, and two complete quantized programs."""
import json,sys,time
from pathlib import Path
from unified_v1_cad import execute_completed,parse_certified_probe
from pointer_v06_cad_worker import state_from_prefix,empty_state,lower_action_v03,_geometry_record
from mixed500k_asset_reader import read_json
from token_v1 import compile_record
from cadquery2crs.crs.geometry.profiles import profile_wires
from cadquery2crs.crs.geometry.curves import profile_edge
from sketch_v22_occ import install_exact_knot_constructor
import cadquery as cq


def main():
 install_exact_knot_constructor();out=Path('outputs/unified_v1/execution-final');out.mkdir(parents=True,exist_ok=True)
 rows=json.load(open('/mnt/afs/L202500475/experiments/pre500k-contract-freeze-20261103/configs/contract-cohort.json'))['records'];extra=json.load(open('outputs/unified_v1/edge-cohort.json'))['records'];results=[]
 for row in [rows[3]]:
  s=read_json(row['assets']['existing_bplus'])['supervision'];p=compile_record(s);raw=read_json(row['assets']['crs']);path=out/'split-source.json';path.write_text(json.dumps(raw));state=state_from_prefix(path,13);b=p['action_boundaries'][13]
  try:
   new,roots=execute_completed(p['value_ids'][b['start']:b['end']],p['entity_refs'][b['start']:b['end']],p['vocabulary'],state,final=True);results.append({'kind':'SplitFeature','sample':row['identity'],'success':True,'result_roots':roots})
  except Exception as e:results.append({'kind':'SplitFeature','sample':row['identity'],'success':False,'error':repr(e)})
 for row in [rows[-1]]+extra[:2]:
  s=read_json(row['assets']['existing_bplus'])['supervision'];p=compile_record(s);b=p['action_boundaries'][0]
  try:
   new,_=execute_completed(p['value_ids'][b['start']:b['end']],p['entity_refs'][b['start']:b['end']],p['vocabulary'],empty_state());f=new.features[new.sequence[0]['feature']];faces=[]
   for profile in f['profiles'].values():
    outer,inner=profile_wires(profile,f['transform']);face=cq.Face.makeFromWires(outer,inner);faces.append({'valid':face.isValid(),'area_mm2':face.Area(),'wires_closed':all(w.IsClosed() for w in [outer,*inner])})
   result={'kind':'Sketch_faces','sample':row['identity'],'success':all(x['valid'] and x['wires_closed'] for x in faces),'faces':faces}
   if row is rows[-1]:
    raw=read_json(row['assets']['crs']);oldcurve=next(iter(raw['features'][raw['sequence'][0]['feature']]['profiles'].values()))['loops'][0]['profile_curves'][0];newcurve=next(iter(f['profiles'].values()))['loops'][0]['profile_curves'][0]
    frame=f['transform'];oldedge=profile_edge(oldcurve,frame);newedge=profile_edge(newcurve,frame)
    errors=[]
    for a,b in ((oldedge,newedge),(newedge,oldedge)):
     for pt in a.positions([i/32 for i in range(33)]):errors.append(cq.Vertex.makeVertex(*pt.toTuple()).distance(b))
    result['sampled_bidirectional_point_to_curve_max_mm']=max(errors);result['distance_sample_count']=66
   results.append(result)
  except Exception as e:results.append({'kind':'Sketch_faces','sample':row['identity'],'success':False,'error':repr(e)})
 for row in [rows[0],extra[-1]]:
  s=read_json(row['assets']['existing_bplus'])['supervision'];p=compile_record(s);state=empty_state();commits=0
  try:
   for b in p['action_boundaries']:
    state,roots=execute_completed(p['value_ids'][b['start']:b['end']],p['entity_refs'][b['start']:b['end']],p['vocabulary'],state,final=b is p['action_boundaries'][-1]);commits+=1
   results.append({'kind':'full_quantized_program','sample':row['identity'],'success':True,'actions':commits,'result_roots':roots})
  except Exception as e:results.append({'kind':'full_quantized_program','sample':row['identity'],'success':False,'committed_actions':commits,'error':repr(e)})
  (out/'report.json').write_text(json.dumps(results,indent=2))
 print(json.dumps(results,indent=2));(out/'report.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
