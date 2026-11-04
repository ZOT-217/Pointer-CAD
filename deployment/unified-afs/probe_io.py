"""Small Train-only local I/O probe; no model forward or optimizer."""
import json,os,sys,time,tempfile,statistics
from pathlib import Path
from types import SimpleNamespace
import torch
from scripts.unified_local_compiled import read_compiled
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.backbone_qwen35 import load_processor
W=Path(os.environ['CAD_DATA_ROOT']);c=json.loads((W/'code/configs/unified_v1/production.json').read_text());root=Path(c['compiled_train'])
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith('/mnt/aoss/'):
  raise RuntimeError('AOSS is forbidden during local probe')
sys.addaudithook(guard)
processor=load_processor(c['model']);model=SimpleNamespace(encode_visual=lambda p,g:torch.zeros(1));rows=[json.loads(l) for l in (root/'records.jsonl').open()]
compiled=[]
for ri in (0,4202,842):
 times=[]
 for _ in range(3):
  t=time.perf_counter();p=read_compiled(root/rows[ri]['path']);times.append(time.perf_counter()-t)
 compiled.append({'record_index':ri,'seconds':times})
results=[]
with tempfile.TemporaryDirectory(prefix='unified-native-probe-') as scratch:
 corpus=CompiledActions(root,processor,model,scratch,c['max_action_tokens'],topology_root=c['pointer_topology_root'])
 try:
  for ri,ai in [(0,1),(0,2),(4202,8),(4202,8),(842,15)]:
   hit=corpus.cache_id==ri;t=time.perf_counter();item,n=corpus.item(ri,ai);elapsed=time.perf_counter()-t
   assert corpus.last_skip is None
   results.append({'record_index':ri,'identity':rows[ri]['identity'],'action':ai,'input_tokens':n,'same_record_cache':hit,'data_prepare_seconds':elapsed,'topology_resolver':hasattr(item[3],'pointer_topology_resolver')})
  assert results[-1]['identity'][1]=='sample-08257' and results[-1]['topology_resolver']
 finally:corpus.close()
result={'compiled_random_access':compiled,'tmp_native_cache_actions':results,'visual_stub':True,'aoss_opens_forbidden':True,'model_forward':False,'scope':'three Train records; warm filesystem/order effects; not GPU throughput or generalization'}
(W/'transfer/io-probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
