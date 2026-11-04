"""Real Qwen3.5 full causal forward versus incremental inference cache parity."""
import argparse,json
from pathlib import Path
import torch
from models.crs_pointercad.token_v1_model import load_checkpoint,native_maps,prefix_embeddings
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.backbone_qwen35 import load_processor

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--compiled',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 torch.set_num_threads(4);out=a.output;out.mkdir(parents=True,exist_ok=True)
 model=load_checkpoint(torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True),torch.device('cpu')).eval()
 corpus=CompiledActions(a.compiled,load_processor(model.configured_base_model),model,out/'cache',10000)
 try:
  item,_=corpus.item(0,2);prefix,p,ai,state,brep,visual=item;b=p['action_boundaries'][ai]
  with torch.no_grad():
   maps=native_maps(model,state,brep);ids,pref,grid=prefix_embeddings(model,prefix,state,maps,visual)
   # BOS then operation label. No teacher entity or future labels enter either query.
   values=torch.tensor([[model.value_vocabulary.index('BOS'),p['value_ids'][b['start']]]]);feedback=model.value_embedding(values).to(pref.dtype)
   rope=torch.cat((ids,ids[:,-1:].expand(1,2)),1);mask=torch.ones_like(rope);positions=model._vlm_position_ids(rope,mask,grid)
   full=model._backbone_forward(torch.cat((pref,feedback),1),mask,positions).last_hidden_state[:,-1]
   first=model._backbone_forward(torch.cat((pref,feedback[:,:1]),1),mask[:,:-1],positions[...,:-1],use_cache=True)
   incremental=model._backbone_forward(feedback[:,1:],mask,positions[...,-1:],use_cache=True,past_key_values=first.past_key_values).last_hidden_state[:,-1]
   max_error=float((full.float()-incremental.float()).abs().max());mean_error=float((full.float()-incremental.float()).abs().mean())
   a=model.value_head(full.float());b=model.value_head(incremental.float());same=int(a.argmax())==int(b.argmax())
   if not torch.isfinite(incremental).all() or not same or mean_error>.1:raise ValueError(f'cache parity failure {max_error}, {mean_error}, {same}')
   result={'device':'cpu','dtype':'bfloat16','hidden_max_abs_error':max_error,'hidden_mean_abs_error':mean_error,'value_argmax_equal':same,'cache_type':type(first.past_key_values).__name__}
   (out/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
 finally:corpus.close()
if __name__=='__main__':main()
