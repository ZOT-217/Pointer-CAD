"""Bounded remote readback through the real trainer reader. No model training."""
import argparse,json,os,sys,time
from pathlib import Path
from types import SimpleNamespace
import torch
from scripts.unified_local_compiled import read_compiled
from models.crs_pointercad.token_v1 import VERSION,validate_vocabulary,decode
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.backbone_qwen35 import load_processor

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 def forbid_aoss(event,args):
  if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith('/mnt/aoss/'):
   raise RuntimeError('unexpected training AOSS read')
 sys.addaudithook(forbid_aoss)
 c=json.loads((a.root/'code/configs/unified_v1/production.json').read_text());v=json.loads((a.root/'supervision/vocabulary.json').read_text())['vocabulary'];validate_vocabulary(v)
 samples=[];counts={}
 for split,expected in [('train',(41285,500018)),('val',(768,13811)),('test',(1536,27050))]:
  root=a.root/'supervision'/split;marker=json.loads((root/'complete.json').read_text());rows=[json.loads(l) for l in (root/'records.jsonl').read_text().splitlines()]
  assert (len(rows),sum(r['actions'] for r in rows))==expected and marker['format']==VERSION and marker['vocabulary_size']==len(v)==c['vocabulary_size']
  chosen={}
  for row in rows:chosen.setdefault(row['source'],row)
  for row in chosen.values():
   payload=read_compiled(root/row['path']);s=payload['supervision'];assert s['format']==VERSION and s['vocabulary']==v
   decode(s['value_ids'],s['entity_refs'],v);samples.append({'split':split,'source':row['source'],'identity':row['identity'],'decode':True})
  counts[split]={'records':len(rows),'actions':sum(r['actions'] for r in rows)}
 model=SimpleNamespace(encode_visual=lambda pixels,grid:torch.zeros(1))
 corpus=CompiledActions(c['compiled_train'],load_processor(c['model']),model,a.root/'readback-cache',c['max_action_tokens'],topology_root=c['pointer_topology_root']);loads=[]
 try:
  for ri,ai in ((0,2),(342,0),(842,15)):
   started=time.monotonic();item,n=corpus.item(ri,ai);assert corpus.last_skip is None and item[1]['vocabulary']==v
   loads.append({'record_index':ri,'action':ai,'identity':corpus.rows[ri]['identity'],'input_tokens':n,'seconds':time.monotonic()-started,'topology_receipt':hasattr(item[3],'pointer_topology_resolver')})
 finally:corpus.close()
 report={'status':'PASSED','format':VERSION,'vocabulary_size':len(v),'counts':counts,'samples':samples,'real_CompiledActions':loads,'visual_stub':True,'aoss_opens_forbidden':True,'existing_training_paths_modified':False,'training_started':False}
 (a.root/'READY.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
