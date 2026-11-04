"""CPU check: actual live Native snapshots enter exactly typed model banks."""
import argparse,json,subprocess
from pathlib import Path
import torch
from models.crs_pointercad.token_v1_model import load_checkpoint,native_maps
from models.crs_pointercad.brep_bridge import load_prepared_state
from models.crs_pointercad.contracts import PointerType

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--tokens',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 torch.set_num_threads(4);out=a.output;out.mkdir(parents=True,exist_ok=True)
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True);model=load_checkpoint(saved,torch.device('cpu')).eval()
 p=json.load(open(a.tokens));worker=subprocess.Popen(['/root/miniconda/envs/cadquery2crs/bin/python','-u','scripts/unified_v1_worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(out/'worker.log').open('w'),text=True)
 def call(**r):
  worker.stdin.write(json.dumps(r)+'\n');worker.stdin.flush();result=json.loads(worker.stdout.readline())
  if not result['ok']:raise ValueError(result['error'])
  return result['result']
 try:
  call(op='initialize')
  for b in p['action_boundaries'][:2]:result=call(op='commit',value_ids=p['value_ids'][b['start']:b['end']],entity_refs=p['entity_refs'][b['start']:b['end']],vocabulary=p['vocabulary'])
  state,brep=load_prepared_state(result['snapshot']);state.certified_snapshot=state.active_brep_state
  with torch.no_grad():
   maps=native_maps(model,state,brep);banks={}
   for kind in (PointerType.EDGE,PointerType.FACE,PointerType.BODY,PointerType.PROFILE):
    bank=model.candidate_view(state,kind,native_maps=maps)
    keys=[entry.external_key for entry in bank];expected=[c.key for c in state.certified_snapshot.candidates(kind.value[4:],include_historical=True)]
    assert keys==expected
    scores=model.query_heads.score(torch.zeros(model.hidden_dim),bank,kind);assert torch.isfinite(scores).all()
    for key in keys:assert key.owner is not None and type(key.local_index) is int
    banks[kind.value]=len(bank)
  receipt={'banks':banks,'live_candidate_identity_and_order':True,'scores_finite':True,'device':'cpu'}
  (out/'report.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
 finally:
  worker.stdin.write(json.dumps({'op':'close'})+'\n');worker.stdin.flush();worker.stdin.close();worker.wait(timeout=30)
if __name__=='__main__':main()
