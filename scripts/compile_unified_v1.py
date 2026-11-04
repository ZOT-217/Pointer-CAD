"""Parallel CPU compiler over canonical membership; reuse existing image prefixes.

No asset packing, geometry replay, certification, truncation or split changes.
Each source row has either a compiled output or an explicit failure entry.
A failed record prevents the completion marker and therefore production training.
"""
import argparse,gzip,hashlib,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models/crs_pointercad'))
from token_v1 import compile_record,decode,VERSION
from mixed500k_asset_reader import read_json
from validate_unified_compilation import validate_compilation


def compile_one(job):
    row,old_entry,old_root,out_root=job
    try:
        with gzip.open(Path(old_root)/old_entry['path'],'rt') as f:old=json.load(f)
        if old['record_key']!=row['record_key'] or old['asset_references']!=row['assets']:raise ValueError('canonical membership/assets differ')
        s=read_json(row['assets']['existing_bplus'])['supervision'];p=compile_record(s)
        validate_compilation(s,p)
        decode(p['value_ids'],p['entity_refs'],p['vocabulary'])
        seq=old['l5'];prefix={k:seq[k] for k in ('image_grid_thw','visual_token_positions','context_position')}
        prefix['input_ids']=seq['input_ids'][:seq['conditioning_end']]
        if len(p['action_boundaries'])!=row['action_count']:raise ValueError('action count differs')
        payload={'format':VERSION,'record_key':row['record_key'],'identity':row['identity'],'asset_references':row['assets'],'supervision':p,'prefix':prefix,'source':row['source'],'split':row['split'],'operation_histogram':row['operation_histogram']}
        name=hashlib.sha256(row['record_key'].encode()).hexdigest()[:24]+'.json.gz';dest=Path(out_root)/'records'/name
        if dest.exists():raise FileExistsError(dest)
        tmp=dest.with_suffix('.partial')
        with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(payload,f,separators=(',',':'),allow_nan=False)
        os.replace(tmp,dest)
        lengths=[b['end']-b['start'] for b in p['action_boundaries']]
        return {'record_key':row['record_key'],'identity':row['identity'],'path':'records/'+name,'actions':row['action_count'],
                'source':row['source'],'split':row['split'],'operation_histogram':row['operation_histogram'],'tokens':len(p['value_ids']),'max_action_tokens':max(lengths),'conditioning_tokens':len(prefix['input_ids']),
                'action_tokens':lengths,'quantization':p['quantization'],'status':'compiled'}
    except Exception as e:return {'record_key':row['record_key'],'identity':row['identity'],'actions':row['action_count'],'status':'failed','error':repr(e)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=Path,required=True);ap.add_argument('--source-compiled',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int);ap.add_argument('--production',action='store_true');a=ap.parse_args()
    if a.output.exists():raise FileExistsError('new output required')
    if a.production and a.limit is not None:raise ValueError('production cannot limit canonical membership')
    rows=[json.loads(l) for l in a.index.read_text().splitlines() if l.strip()]
    if len({r['record_key'] for r in rows})!=len(rows):raise ValueError('duplicate canonical records')
    old={r['record_key']:r for r in map(json.loads,(a.source_compiled/'records.jsonl').read_text().splitlines())}
    if a.production:
        complete=json.loads((a.source_compiled/'complete.json').read_text())
        if complete['mode']!='production' or set(old)!=set(r['record_key'] for r in rows):raise ValueError('source completion/membership mismatch')
    if a.limit is not None:rows=rows[:a.limit]
    (a.output/'records').mkdir(parents=True)
    run={'format':VERSION,'index':str(a.index.resolve()),'source_compiled':str(a.source_compiled.resolve()),'production':a.production,'records':len(rows),'actions':sum(r['action_count'] for r in rows),'workers':a.workers}
    (a.output/'run.json').write_text(json.dumps(run,indent=2));started=time.monotonic();counts={'compiled':0,'failed':0};max_action=0;total=0
    # map is ordered: output index remains identical to the canonical split.
    with ProcessPoolExecutor(max_workers=a.workers) as pool,(a.output/'records.jsonl').open('x') as index:
        jobs=((r,old[r['record_key']],str(a.source_compiled),str(a.output)) for r in rows)
        for entry in pool.map(compile_one,jobs,chunksize=8):
            index.write(json.dumps(entry)+'\n');index.flush();counts[entry['status']]+=1
            max_action=max(max_action,entry.get('max_action_tokens',0));total+=entry.get('tokens',0)
            if entry['status']=='failed' or sum(counts.values())%100==0:print(json.dumps({'progress':counts,'record':entry['record_key'],'error':entry.get('error')}),flush=True)
    report={**run,**counts,'tokens':total,'max_action_tokens':max_action,'seconds':time.monotonic()-started,'mode':'production' if a.production else 'bounded_probe'}
    (a.output/('complete.json' if not counts['failed'] else 'incomplete.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if counts['failed']:raise SystemExit(2)
if __name__=='__main__':main()
