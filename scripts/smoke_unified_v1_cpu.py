"""One real Qwen3.5/Native action forward/backward and portable checkpoint readback."""
import argparse,gzip,json,time
from pathlib import Path
import torch
from models.crs_pointercad.token_v1_model import create_from_step0,action_loss,checkpoint_payload,load_checkpoint,generate_action
from models.crs_pointercad.token_v1_data import CompiledActions
from scripts.unified_local_compiled import read_compiled
from models.crs_pointercad.token_v1 import decode
from models.crs_pointercad.backbone_qwen35 import load_processor

def main():
 p=argparse.ArgumentParser();p.add_argument('--compiled',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
 row=json.loads((Path(a.compiled)/'records.jsonl').read_text().splitlines()[0])
 payload=read_compiled(Path(a.compiled)/row['path'])
 started=time.monotonic();model=create_from_step0('/mnt/afs/L202500475/Pointer-CAD-unified-integration-20261102/outputs/integration/initialization/step0.pt',payload['supervision']['vocabulary'],torch.device('cpu'),model_path='/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B')
 model.train();model.base_model.model.visual.eval();corpus=CompiledActions(a.compiled,load_processor(model.configured_base_model),model,a.output/'cache',10000)
 try:
  item,n=corpus.item(0,2);prefix,s,ai,state,brep,visual=item
  loss,metrics,details=action_loss(model,prefix,s,ai,state,brep,visual_features=visual,return_details=True)
  checked=0
  for (position,kind,bank,index),mask in zip(details['slots'],details['valid_masks']):
   assert bool(mask[index])
   if position+1<details['inputs'].shape[1]:
    token=s['value_ids'][s['action_boundaries'][ai]['start']+position]
    expected=model.value_embedding(torch.tensor(token))+model.feedback_for(kind,bank,index)
    torch.testing.assert_close(details['inputs'][0,position+1],expected)
    checked+=1
  loss.backward()
  gradients={}
  for group,prefixes in {'value':('value_head.','value_embedding.'),'pointer':('query_heads.',),'gnn':('brep.graph_encoder.',),'lora':()}.items():
   gradients[group]=sum(float(p.grad.float().square().sum()) for name,p in model.named_parameters() if p.grad is not None and (('lora_' in name) if group=='lora' else name.startswith(prefixes)))
  if not bool(torch.isfinite(loss)) or any(not v>0 for v in gradients.values()):raise ValueError('nonfinite/missing gradients: '+str(gradients))
  saved=checkpoint_payload(model,0);torch.save(saved,a.output/'new-step0.pt');read=torch.load(a.output/'new-step0.pt',weights_only=False,map_location='cpu',mmap=True)
  assert read['vocabulary']==list(model.value_vocabulary) and all(torch.equal(v,read['model'][k]) for k,v in saved['model'].items())
  assert model.value_embedding.num_embeddings==model.value_head.out_features==len(payload['supervision']['vocabulary'])
  model.zero_grad(set_to_none=True);model.eval()
  sketch,_=corpus.item(0,0);sp,ss,si,st,sb,sv=sketch;b=ss['action_boundaries'][0]
  fixed=ss['value_ids'][b['start']:b['end']]
  values,entities=generate_action(model,sp,st,sb,visual_features=sv,max_tokens=len(fixed)+1,forced_values=fixed)
  assert values==fixed
  atoms,_=decode(values,entities,ss['vocabulary']);assert atoms[-1]=='<es>'
  generation={'mode':'fixed Label/Value mechanical inference; fresh weights; not learned performance','tokens':len(values),'decoded_termination':atoms[-1]}
  report={'vocabulary_size':len(model.value_vocabulary),'bounded_generation':generation,'identity':row['identity'],'action':2,'input_tokens':n,'loss':float(loss.detach()),'metrics':{k:float(v.detach()) if torch.is_tensor(v) else v for k,v in metrics.items()},'gradient_squares':gradients,'checkpoint_tensor_readback':True,'actual_key_masks_and_next_position_feedback_checked':checked,'optimizer_updates':0,'device':'cpu','seconds':time.monotonic()-started}
  (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 finally:corpus.close()
if __name__=='__main__':main()
