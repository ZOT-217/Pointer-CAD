"""Inspect only explicit compilation failures; no geometry replay or dataset scans."""
import json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models/crs_pointercad'))
from token_v1 import numeric_role,quantize
from mixed500k_asset_reader import read_json

root=Path('/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-v1-20261103');output=[]
for split in ('train','val','test'):
 failed={r['record_key']:r for r in map(json.loads,(root/split/'records.jsonl').read_text().splitlines()) if r['status']=='failed'}
 for line in open('/mnt/aoss/mixed500k-v3/indexes/'+split+'_records.jsonl'):
  row=json.loads(line)
  if row['record_key'] not in failed:continue
  entry={'split':split,**failed[row['record_key']]};bad=[]
  if 'out of range' in entry['error']:
   s=read_json(row['assets']['existing_bplus'])['supervision'];tokens=s['command']['tokens']
   for d in s['command']['emission_descriptors']:
    if d['category']!='numeric':continue
    role=numeric_role(d)
    if role=='integer':continue
    v=float(tokens[d['position']])
    try:quantize(v,role)
    except ValueError as e:bad.append({'path':d['json_path'],'role':role,'value':v,'error':str(e)})
  entry['out_of_range_fields']=bad;output.append(entry)
Path('docs/unified_v1/FAILED_SAMPLES.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({'failed_records':len(output),'out_of_range_fields':sum(len(r['out_of_range_fields']) for r in output)}))
