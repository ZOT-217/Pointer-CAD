"""Summarize persisted bounded probes and all attempted canonical compile rows."""
import argparse,json,statistics
from collections import Counter,defaultdict
from pathlib import Path

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=Path('docs/unified_v1/VALIDATION.json'));a=ap.parse_args()
 root=Path('outputs/unified_v1');probe=json.loads((root/'probe-03/report.json').read_text());extra=json.loads((root/'edge-probe-01/report.json').read_text());execution=json.loads((root/'execution-final/report.json').read_text())
 operations=probe['operations'];split=next(x for x in execution if x['kind']=='SplitFeature');operations['SplitFeature']={'sample':split['sample'][1],'action':13,'success':split['success'],'fix':'derive Plane3D type tag in new CRS adapter'}
 lengths=[];operations_lengths=defaultdict(list);records=[]
 for line in (root/'contract-compiled/records.jsonl').read_text().splitlines():
  r=json.loads(line);lengths+=r['action_tokens'];records.append({'identity':r['identity'],'actions':r['actions'],'cad_tokens':r['tokens'],'max_action_tokens':r['max_action_tokens'],'conditioning_tokens':r['conditioning_tokens'],'max_input_tokens':r['max_action_tokens']+r['conditioning_tokens']})
 for p in (root/'probe-03').glob('*.tokens.json'):
  d=json.loads(p.read_text())
  for b in d['action_boundaries']:
   op=d['vocabulary'][d['value_ids'][b['start']]];operations_lengths[op].append(b['end']-b['start'])
 def stats(v):
  v=sorted(v);return {'count':len(v),'min':min(v),'median':statistics.median(v),'p95':v[int((len(v)-1)*.95)],'max':max(v),'sum':sum(v)}
 continuous={};curves=Counter();quant=defaultdict(lambda:dict(count=0,error_sum=0.,max=0.))
 for r in probe['records']+extra['records']:
  for role,q in r.get('quantization',{}).items():
   quant[role]['count']+=q['count'];quant[role]['error_sum']+=q['count']*q['mae'];quant[role]['max']=max(quant[role]['max'],q['max'])
  for curve in r.get('curve_geometry',[]):curves[curve['type']]+=1
 for role,q in quant.items():continuous[role]={'emitted_values':q['count'],'mae':q['error_sum']/q['count'],'max':q['max']}
 production={};failures=[]
 for split_name in ('train','val','test'):
  path=Path('/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-v1-20261103')/split_name
  summary=next((path/n for n in ('complete.json','incomplete.json') if (path/n).exists()),None)
  if summary is None:production[split_name]={'status':'running'};continue
  production[split_name]=json.loads(summary.read_text())
  entries=[json.loads(l) for l in (path/'records.jsonl').read_text().splitlines()];failed=[r for r in entries if r['status']=='failed'];failures.extend([{'split':split_name,**r} for r in failed])
  production[split_name]['failure_categories']=dict(Counter('out_of_range' if 'out of range' in r['error'] else 'collapsed_geometry' if 'collapsed' in r['error'] else r['error'] for r in failed))
  production[split_name]['index_records']=len(entries);production[split_name]['index_actions']=sum(r['actions'] for r in entries)
  v=[n for r in entries if r['status']=='compiled' for n in r['action_tokens']]
  if v:production[split_name]['successful_action_token_statistics']=stats(v)
  inputs=[(r['max_action_tokens']+r['conditioning_tokens'],r) for r in entries if r['status']=='compiled']
  maximum,largest=max(inputs,key=lambda x:x[0]);production[split_name]['max_input_tokens']=maximum;production[split_name]['largest_record']=largest['identity']
  production[split_name]['actions_over_16384_with_conditioning']=sum(n+r['conditioning_tokens']>16384 for r in entries if r['status']=='compiled' for n in r['action_tokens'])
 result={'contract':probe['contract'],'bounded_records':records,'bounded_actions':stats(lengths),'tokens_per_operation':{k:stats(v) for k,v in operations_lengths.items()},'parser_records':{'passed':probe['parser_success']+extra['parser_success'],'total':len(probe['records'])+len(extra['records'])},'pointer_associations':sum(r.get('pointers',0) for r in probe['records']),
         'operations_execution':operations,'geometry_and_full_programs':execution,'bounded_quantization':continuous,'sampled_curve_types':dict(curves),'real_cpu_training_path':json.loads((root/'real-cpu-01/report.json').read_text()),'checkpoint_load':json.loads((root/'checkpoint-load/report.json').read_text()),'oversized_action':json.loads((root/'skip-check/report.json').read_text()),'production':production,'failed_records':failures,'gpu_training_launched':False,'worker_protocol':json.loads((root/'worker-smoke/report.json').read_text()),'live_model_banks':json.loads((root/'live-bank-check/report.json').read_text()),'inference_cache':json.loads((root/'cache-check/report.json').read_text())}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'parser':result['parser_records'],'bounded':result['bounded_actions'],'production':{k:dict(records=v.get('records'),compiled=v.get('compiled'),failed=v.get('failed'),status=v.get('status')) for k,v in production.items()}}))
if __name__=='__main__':main()
