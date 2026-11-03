"""Bounded numeric/Sketch repair evidence. Never compiles full canonical splits."""
import argparse, collections, hashlib, importlib.util, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models/crs_pointercad'))
from mixed500k_asset_reader import read_json
import token_v1 as codec
OUT=ROOT/'outputs/numeric_repair'

def prepare():
    failures=json.loads((ROOT/'docs/unified_v1/FAILED_SAMPLES.json').read_text())
    failed={x['record_key']:x for x in failures}; rows=[]
    for split,n in [('train',64),('val',8),('test',8)]:
        groups=collections.defaultdict(list)
        for line in open('/mnt/aoss/mixed500k-v3/indexes/'+split+'_records.jsonl'):
            row=json.loads(line);row['split']=split
            if row['record_key'] in failed:
                row['cohort']='previous_failure';rows.append(row)
            else:groups[row['identity'][0].split('-train')[0].split('-val')[0].split('-test')[0]].append(row)
        for g in groups.values():g.sort(key=lambda r:hashlib.sha256(r['record_key'].encode()).hexdigest())
        chosen=[]
        while len(chosen)<n:
            for g in groups.values():
                if g and len(chosen)<n:chosen.append(g.pop())
        for row in chosen:row['cohort']='successful_regression';rows.append(row)
    contract=json.load(open('/mnt/afs/L202500475/experiments/pre500k-contract-freeze-20261103/configs/contract-cohort.json'))['records']
    seen={r['record_key'] for r in rows}
    for row in contract:
        if row['record_key'] not in seen:row.update(split='train',cohort='contract');rows.append(row)
    (OUT/'cohort.json').write_text(json.dumps(rows,indent=2))
    (OUT/'baseline-head.txt').write_text('274d22c2359741b179dbf8210605e107facaf4a5\n')
    print(collections.Counter((r['split'],r['cohort']) for r in rows))

def load_baseline():
    spec=importlib.util.spec_from_file_location('baseline',OUT/'baseline_codec.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--baseline',action='store_true');ap.add_argument('--split',choices=['train','val','test','all'],default='train');ap.add_argument('--tag',default='probe');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare:prepare();return
    m=load_baseline() if a.baseline else codec
    rows=json.load(open(OUT/'cohort.json'));results=[]
    for row in rows:
        if a.split!='all' and row['split']!=a.split:continue
        result={k:row[k] for k in ('record_key','identity','split','cohort')}
        try:
            s=read_json(row['assets']['existing_bplus'])['supervision'];p=m.compile_record(s);atoms,_=m.decode(p['value_ids'],p['entity_refs'],p['vocabulary'])
            result.update(success=True,tokens=len(p['value_ids']),actions=len(p['action_boundaries']),quantization=p['quantization'])
        except Exception as e:result.update(success=False,error=repr(e))
        results.append(result);(OUT/(a.tag+'.json')).write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='quantization'}),flush=True)
    print('SUMMARY',collections.Counter((r['cohort'],r['success']) for r in results))
if __name__=='__main__':main()
