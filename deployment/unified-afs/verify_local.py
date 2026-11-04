"""Bounded final local-loader readback; reject every AOSS file open."""
import gzip,io,json,os,sys,zipfile,time
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
from scripts.mixed500k_asset_reader import AssetReader,read_json,_local_map
from scripts.unified_local_compiled import read_compiled
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.backbone_qwen35 import load_processor
W=Path(os.environ['CAD_DATA_ROOT']);OLD=W.parent/'mixed500k-v3-sketch-v22-20261103'
def forbid_remote(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith('/mnt/aoss/'):
  raise RuntimeError('Unexpected AOSS open: '+os.fsdecode(args[0]))
sys.addaudithook(forbid_remote)
config=json.loads((W/'code/configs/unified_v1/production.json').read_text())
saved=torch.load(config['initialization'],map_location='cpu',weights_only=False,mmap=True)
assert saved['global_step']==0 and saved['metadata']['initialization_id']=='pre500k-a8843bcf99455af68fb9d8cb'
del saved
mapping=_local_map(os.environ['CAD_MLLM_LOCAL_ASSET_MAP']);assert str(OLD) not in json.dumps(mapping)
local_paths={}
def local_locator(ref):
 src=ref.get('path') or ref['archive'];rel=src.removeprefix('/mnt/aoss/');assert src.startswith('/mnt/aoss/')
 mapped=mapping['files'].get(rel) if 'path' in ref else mapping['ranges'].get(rel,{}).get(f"{ref['offset']}:{ref['size']}")
 if mapped:
  path=mapped.get('path') or mapped['archive'];assert path.startswith(str(W.parent)+'/');return
 p=W/'assets/aoss'/rel
 if str(p) not in local_paths:local_paths[str(p)]=p.is_file()
 assert local_paths[str(p)],src
splits={};samples=[];references=0
for split,expected in [('train',(41285,500018)),('val',(768,13811)),('test',(1536,27050))]:
 root=W/'supervision'/split;rows=[json.loads(l) for l in (root/'records.jsonl').open()];canonical=[json.loads(l) for l in (W/f'release/indexes/{split}_records.jsonl').open()]
 marker=json.loads((root/'complete.json').read_text());assert marker['failed']==0 and marker['format']=='unified-cad-10bit-v1-numeric-r2'
 assert (len(rows),sum(r['actions'] for r in rows))==expected
 assert [r['record_key'] for r in rows]==[r['record_key'] for r in canonical]
 chosen={}
 for ri,(r,c) in enumerate(zip(rows,canonical)):
  a=c['assets']
  for ref in [*a['rgb'],a['native_v2']['record.pack'],a['existing_bplus']]:local_locator(ref);references+=1
  if r['source'] not in chosen:chosen[r['source']]=(ri,r)
 for source,(ri,r) in chosen.items():
  p=read_compiled(root/r['path']);assert p['record_key']==r['record_key'];assert p['format']==marker['format'];a=p['asset_references']
  for ref in a['rgb']:
   with AssetReader(ref) as f,Image.open(io.BytesIO(f.read())) as im:im.load()
  with zipfile.ZipFile(AssetReader(a['native_v2']['record.pack'])) as z:assert z.namelist()
  overlay=read_json(a['existing_bplus']);assert len(overlay['supervision']['command']['action_boundaries'])==r['actions']
  samples.append({'split':split,'source':source,'record_key':r['record_key'],'rgb_views':len(a['rgb']),'native_zip':True,'original_bplus':True})
 splits[split]={'records':len(rows),'actions':sum(r['actions'] for r in rows),'ordered_membership':True}
processor=load_processor(config['model']);model=SimpleNamespace(encode_visual=lambda pixels,grid:torch.zeros(1))
corpus=CompiledActions(config['compiled_train'],processor,model,W/'transfer/loader-cache',config['max_action_tokens'],topology_root=config['pointer_topology_root'])
loaded=[]
try:
 for ri,ai in [(0,1),(0,2),(4202,8),(4202,8),(342,2)]:
  cache_hit=corpus.cache_id==ri;began=time.perf_counter()
  item,n=corpus.item(ri,ai);prefix,p,action,state,brep,visual=item;assert corpus.last_skip is None and action==ai
  loaded.append({'record_index':ri,'data_prepare_seconds':time.perf_counter()-began,'same_record_cache':cache_hit,'identity':corpus.rows[ri]['identity'],'action':ai,'input_tokens':n,'execution_id':state.certified_provenance['execution_id'],'topology_resolver':hasattr(state,'pointer_topology_resolver')})
finally:corpus.close()
result={'status':'READY_FOR_LOCAL_DATA_READ','splits':splits,'asset_reference_coverage':references,'coverage_method':'existing complete asset staging receipt + relocated mappings + missing-container existence; no raw asset rehash','nine_source_split_samples':samples,'real_CompiledActions_loads':loaded,'aoss_opens_forbidden':True,'step0_identity_verified':True,'visual_stub':True,'model_forward':False,'gpu_training_started':False}
(W/'READY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
