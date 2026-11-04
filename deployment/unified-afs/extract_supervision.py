"""Stage unchanged final bytes in one local tar, using the existing compact pattern."""
import io,json,os,shutil,tarfile,time
from pathlib import Path
W=Path('/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-final-20261104')
S=Path('/mnt/aoss/cad-mllm-stageone/handoffs/unified-token-remote-afs-20261104');D=W/'supervision'
start=time.monotonic();receipt=json.loads((S/'package-receipt.json').read_text());blob=(S/'final-supervision.tar').read_bytes();assert len(blob)==receipt['tar_bytes']
with tarfile.open(fileobj=io.BytesIO(blob)) as tar:members=tar.getmembers()
assert len(members)==receipt['files'] and sum(m.size for m in members)==receipt['payload_bytes']
if D.exists() and not (D/'compiled-locations.json').exists():D.rename(W/'transfer/incomplete-flat-supervision')
(D/'packages').mkdir(parents=True,exist_ok=True);archive=D/'packages/final-supervision.tar';tmp=archive.with_suffix('.partial');tmp.write_bytes(blob);os.replace(tmp,archive)
locations={};markers=[];metadata=0
for m in members:
 p=Path(m.name);assert m.isfile() and not p.is_absolute() and '..' not in p.parts
 if p.suffix=='.gz' and p.parent.name=='records':locations[str(p)]={'archive':str(archive),'offset':m.offset_data,'size':m.size};continue
 if p.name=='complete.json':markers.append(m);continue
 target=D/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(memoryview(blob)[m.offset_data:m.offset_data+m.size]);metadata+=1
(D/'compiled-locations.json').write_text(json.dumps(locations,separators=(',',':')))
for m in markers:
 target=D/m.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(memoryview(blob)[m.offset_data:m.offset_data+m.size])
result={**receipt,'destination':str(D),'local_container':str(archive),'compiled_records':len(locations),'metadata_files':metadata+len(markers),'transfer_seconds':time.monotonic()-start,'storage':'unchanged gzip members + local byte-range index','training_started':False}
(W/'transfer/supervision-complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
