"""Eight target images -> unmasked unified tokens -> completed-action CAD worker."""
import argparse,json,subprocess
from pathlib import Path
import torch
from PIL import Image
from models.crs_pointercad.token_v1_model import load_checkpoint,generate_action
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.brep_bridge import load_prepared_state,FrozenCandidateKey
from models.crs_pointercad.sequence import Stage2QwenCollator

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--images',nargs=8,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--max-actions',type=int,default=128);p.add_argument('--max-tokens',type=int,default=32768);p.add_argument('--cad-python',default='/root/miniconda/envs/cadquery2crs/bin/python');a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 a.output.mkdir(parents=True);saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True);model=load_checkpoint(saved,torch.device(a.device));model.eval();processor=load_processor(model.configured_base_model)
 images=[]
 for path in a.images:
  with Image.open(path) as im:images.append(im.convert('RGB'))
 collator=Stage2QwenCollator(processor,grammar_vocabulary={});_,_,ids,pixels,grid,visual_positions,context=collator._conditioning_prefix({'conditioning':{'text':'Construct the CAD model.','source':'legacy_pointercad_adapter_constant'},'images':images})
 prefix={'input_ids':ids,'image_grid_thw':grid.tolist(),'visual_token_positions':visual_positions,'context_position':context}
 with torch.no_grad():visual=model.encode_visual(pixels,grid).detach()
 worker=subprocess.Popen([a.cad_python,'-u',str(Path(__file__).with_name('unified_v1_worker.py'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(a.output/'worker.log').open('x'),text=True)
 def request(op,**args):
  worker.stdin.write(json.dumps({'op':op,**args})+'\n');worker.stdin.flush();line=worker.stdout.readline()
  if not line:raise RuntimeError('CAD worker exited')
  result=json.loads(line)
  if not result['ok']:raise ValueError(result['error'])
  return result['result']
 trace=[];report={'success':False}
 try:
  current=request('initialize')
  for ai in range(a.max_actions):
   state,brep=load_prepared_state(current['snapshot'])
   def resolve_topology(key):
    rows=request('adjacent_faces',action_index=state.action_index,edge=dict(kind=key.kind,owner=key.owner,local_index=key.local_index))
    return [FrozenCandidateKey.from_dict(row) for row in rows]
   values,entities=generate_action(model,prefix,state,brep,visual_features=visual,max_tokens=a.max_tokens,topology_resolver=resolve_topology)
   entry={'action':ai,'value_ids':values,'entity_refs':entities};trace.append(entry)
   (a.output/'tokens.json').write_text(json.dumps({'vocabulary':model.value_vocabulary,'actions':trace}))
   current=request('commit',value_ids=values,entity_refs=entities,vocabulary=model.value_vocabulary);entry['committed']=True
   if current['finished']:report={'success':True,**request('export',output=str(a.output))};break
  else:raise ValueError('action budget reached; incomplete program rejected')
 except Exception as e:report.update(error=repr(e))
 finally:
  worker.stdin.write(json.dumps({'op':'close'})+'\n');worker.stdin.flush();worker.stdin.close();worker.wait(timeout=30)
  (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
 if not report['success']:raise SystemExit(2)
if __name__=='__main__':main()
