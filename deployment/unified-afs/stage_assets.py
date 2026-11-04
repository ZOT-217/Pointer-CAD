"""Reuse staged immutable assets and copy only missing original B+ byte ranges."""
import concurrent.futures as cf,json,os,shutil,time
from pathlib import Path
W=Path('/mnt/afs/260010167/cad-mllm-stageone-workspace')
OLD=W/'mixed500k-v3-sketch-v22-20261103';NEW=W/'mixed500k-v3-unified-token-final-20261104'
A=NEW/'assets';T=NEW/'transfer';started=time.monotonic()
# Atomic metadata rename retains all geometry/RGB bytes; keep temporary old alias
# until validation and retirement so earlier deployment references remain usable.
if not A.exists():
 (OLD/'assets').rename(A)
 (OLD/'assets').symlink_to(A,target_is_directory=True)
raw=(A/'local-asset-map.json').read_text().replace(str(OLD/'assets'),str(A))
m=json.loads(raw)
(A/'local-asset-map.json').write_text(json.dumps(m,separators=(',',':')))
inventory=json.loads((T/'bplus-inventory.json').read_text())['groups']
(A/'bplus').mkdir(exist_ok=True)
def copy_group(item):
 src,refs=item;relative=src.removeprefix('/mnt/aoss/');full=A/'aoss'/relative
 if full.is_file():return {'source':src,'reused_archive':True,'selected_bytes':sum(r['size'] for r in refs.values()),'mapping':{}}
 name=relative.replace('/','__');dst=A/'bplus'/(name+'.bin');receipt=dst.with_suffix('.json')
 if dst.exists() and receipt.exists():return json.loads(receipt.read_text())
 rows=sorted(refs.values(),key=lambda r:r['offset']);groups=[]
 for r in rows:
  end=r['offset']+r['size']
  if groups and r['offset']-groups[-1][1]<=65536 and end-groups[-1][0]<=32<<20:groups[-1][1]=end;groups[-1][2].append(r)
  else:groups.append([r['offset'],end,[r]])
 locs={};tmp=dst.with_suffix('.partial')
 with open(src,'rb') as f,tmp.open('wb',buffering=8<<20) as g:
  for start,end,rs in groups:
   f.seek(start);data=f.read(end-start)
   if len(data)!=end-start:raise EOFError(src)
   for r in rs:
    offset=g.tell();g.write(memoryview(data)[r['offset']-start:r['offset']-start+r['size']]);locs[f"{r['offset']}:{r['size']}"]={'archive':str(dst),'offset':offset,'size':r['size']}
 os.replace(tmp,dst)
 result={'source':src,'reused_archive':False,'selected_bytes':dst.stat().st_size,'mapping':locs}
 receipt.write_text(json.dumps(result));return result
results=[]
# Two CPU quota; four I/O workers for range copies, not CPU compilation workers.
with cf.ThreadPoolExecutor(max_workers=4) as pool:
 for r in pool.map(copy_group,inventory.items()):
  results.append(r)
  if r['mapping']:m['ranges'].setdefault(r['source'].removeprefix('/mnt/aoss/'),{}).update(r['mapping'])
  if len(results)%20==0:print(json.dumps({'archives_completed':len(results),'archives_total':len(inventory)}),flush=True)
tmp=A/'local-asset-map.json.partial';tmp.write_text(json.dumps(m,separators=(',',':')));os.replace(tmp,A/'local-asset-map.json')
result={'immutable_assets_relocated_from':str(OLD/'assets'),'immutable_assets':str(A),'bplus_archives':len(results),'reused_archives':sum(r['reused_archive'] for r in results),'new_bplus_bytes':sum(r['selected_bytes'] for r in results if not r['reused_archive']),'new_bplus_ranges':sum(len(r['mapping']) for r in results),'seconds':time.monotonic()-started,'workers':4,'cpu_quota':2,'training_started':False}
(T/'assets-complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
