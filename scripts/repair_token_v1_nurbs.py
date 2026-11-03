"""Real large/custom spline metrics and explicit synthetic periodic/weighted OCC cases."""
import json
from repair_token_v1_geometry import *

def record(d):
 return {'type':'NurbsCurve3D','degree':d['degree'],'control_points':[dict(x=p[0],y=p[1],z=0.) for p in d['points']],'knots':d['knots'],'weights':d['weights'],'is_periodic':d['periodic']}

def main():
 install_exact_knot_constructor();out=[]
 cohort=OUT/'nurbs-extra-cohort.json'
 if not cohort.exists():
  existing=json.load(open('/mnt/afs/L202500475/Pointer-CAD-unified-token-v1-20261103/outputs/unified_v1/edge-cohort.json'))['records'][:2]
  cohort.write_text(json.dumps(existing,indent=2))
 rows=json.load(open(cohort))
 for row in rows:
  row['cohort']='additional_existing_nurbs';out.append(check(row))
 synthetic=[]
 for periodic in (True,False):
  d={'degree':2,'points':[[0.,0.],[.01,0.],[.01,.01],[0.,.01]],'knots':[10.,11.,12.,13.,14.] if periodic else [10.,10.,10.,11.,12.,12.,12.],'weights':[1.,2.,.5,1.],'periodic':periodic}
  w=codec.Writer();w.coordinate_state={};w.nurbs(d);r=codec.Reader(w.tokens,w.entities);r.coordinate_state={};back=r.nurbs(2)
  try:synthetic.append({'source':'synthetic','periodic':periodic,**metrics(record(d),record(back))})
  except Exception as e:synthetic.append({'source':'synthetic','periodic':periodic,'error':repr(e)})
 result={'real_additional_records':out,'synthetic_cases':synthetic}
 (OUT/'nurbs-additional.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
