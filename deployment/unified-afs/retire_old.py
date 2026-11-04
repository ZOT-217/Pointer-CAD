"""Retire only the authorized obsolete representation after local readback."""
import concurrent.futures as cf,json,os,time
from pathlib import Path
W=Path('/mnt/afs/260010167/cad-mllm-stageone-workspace');N=W/'mixed500k-v3-unified-token-final-20261104';O=W/'mixed500k-v3-sketch-v22-20261103'
ready=json.loads((N/'READY.json').read_text());assert ready['status']=='READY_FOR_LOCAL_DATA_READ' and ready['aoss_opens_forbidden']
plan=json.loads((N/'transfer/retirement-plan.json').read_text());assert plan['delete_only']==str(O) and not plan['checkpoint_files']
assert (N/'assets/local-asset-map.json').is_file() and (N/'supervision/compiled-locations.json').is_file()
assert str(O) not in (N/'assets/local-asset-map.json').read_text()
started=time.monotonic();receipts=[]
for root in (O,N/'transfer/incomplete-flat-supervision'):
 assert root in (W/'mixed500k-v3-sketch-v22-20261103',N/'transfer/incomplete-flat-supervision')
 if not root.exists():continue
 assert not root.is_symlink()
 files=[];dirs=[];links=[]
 for base,sub,fs in os.walk(root,followlinks=False):
  base=Path(base);dirs.append(base)
  for d in list(sub):
   p=base/d
   if p.is_symlink():links.append(p);sub.remove(d)
  for name in fs:
   p=base/name
   if p.is_symlink():links.append(p)
   else:
    assert p.suffix not in ('.pt','.safetensors','.ckpt'),str(p)
    files.append(p)
 def remove(p):
  n=p.stat().st_size;p.unlink();return n
 with cf.ThreadPoolExecutor(max_workers=16) as pool:total=sum(pool.map(remove,files))
 for p in links:p.unlink()
 for p in sorted(dirs,key=lambda p:len(p.parts),reverse=True):p.rmdir()
 receipts.append({'path':str(root),'regular_files':len(files),'logical_bytes_removed':total,'symlinks_unlinked_without_following':len(links),'absent_after':not root.exists()})
result={'removed':receipts,'seconds':time.monotonic()-started,'immutable_assets_preserved':str(N/'assets'),'canonical_indexes_preserved':str(N/'release'),'models_and_previous_training_outputs_untouched':True}
(N/'transfer/cleanup-receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
