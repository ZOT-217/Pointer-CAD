"""Transfer published final bytes to AFS; no codec or data regeneration."""
import concurrent.futures as cf,io,json,os,tarfile,time
from pathlib import Path
W=Path('/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-final-20261104')
S=Path('/mnt/aoss/cad-mllm-stageone/handoffs/unified-token-remote-afs-20261104');D=W/'supervision';D.mkdir(exist_ok=True)
start=time.monotonic();receipt=json.loads((S/'package-receipt.json').read_text());blob=(S/'final-supervision.tar').read_bytes();assert len(blob)==receipt['tar_bytes']
with tarfile.open(fileobj=io.BytesIO(blob)) as tar:members=tar.getmembers()
assert len(members)==receipt['files'] and sum(m.size for m in members)==receipt['payload_bytes']
for m in members:
 p=Path(m.name);assert m.isfile() and not p.is_absolute() and '..' not in p.parts
for parent in {Path(m.name).parent for m in members}:(D/parent).mkdir(parents=True,exist_ok=True)
def write(m):
 p=D/m.name;t=p.with_suffix(p.suffix+'.partial');t.write_bytes(memoryview(blob)[m.offset_data:m.offset_data+m.size]);os.replace(t,p);return m.size
# 16 I/O workers, not CPU compiler workers. Write completion markers last.
normal=[m for m in members if not m.name.endswith('complete.json')];markers=[m for m in members if m.name.endswith('complete.json')]
with cf.ThreadPoolExecutor(max_workers=16) as pool:total=sum(pool.map(write,normal))
for m in markers:total+=write(m)
result={**receipt,'destination':str(D),'written_bytes':total,'transfer_seconds':time.monotonic()-start,'training_started':False}
(W/'transfer/supervision-complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
