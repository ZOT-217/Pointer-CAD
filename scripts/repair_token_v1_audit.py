"""Role coverage and real spline availability in the frozen bounded cohort."""
import collections,json
from repair_token_v1_probe import ROOT,OUT,codec,read_json

def walk(x,path='$'):
 if isinstance(x,dict):
  if x.get('type')=='NurbsCurve3D':yield path,x
  for k,v in x.items():yield from walk(v,path+'.'+k)
 elif isinstance(x,list):
  for i,v in enumerate(x):yield from walk(v,path+f'[{i}]')

def main():
 roles=collections.defaultdict(list);splines=[];bad=[]
 for row in json.load(open(OUT/'cohort.json')):
  s=read_json(row['assets']['existing_bplus'])['supervision'];raw=read_json(row['assets']['crs'])
  if row['split']=='train':
   for d in s['command']['emission_descriptors']:
    if d['category']!='numeric':continue
    role=codec.numeric_role(d);v=float(s['command']['tokens'][d['position']]);name=role
    if role=='angle':name='twist' if 'twist' in d['json_path'] else 'taper' if 'taper' in d['json_path'] else 'rotation_or_extent'
    roles[name].append(v)
    if role in ('angle','integer'):continue
    try:codec.quantize(v,role)
    except Exception as e:bad.append({'record_key':row['record_key'],'path':d['json_path'],'value':v,'error':repr(e)})
  for path,c in walk(raw):
   splines.append({'record_key':row['record_key'],'identity':row['identity'],'split':row['split'],'path':path,'degree':c['degree'],'poles':len(c['control_points']),'knots':len(c['knots']),'distinct_knots':len(set(c['knots'])),'periodic':c['is_periodic'],'non_unit_weights':any(w!=1 for w in c['weights'])})
 result={'selection_split':'train','roles':{k:{'count':len(v),'min':min(v),'max':max(v)} for k,v in roles.items()},'remaining_source_range_errors':bad,'nurbs_count':len(splines),'periodic_count':sum(x['periodic'] for x in splines),'non_unit_weight_count':sum(x['non_unit_weights'] for x in splines),'splines':splines}
 (OUT/'role-and-nurbs-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='splines'},indent=2))
if __name__=='__main__':main()
