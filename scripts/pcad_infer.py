"""Single-device inference from original images and a new-representation checkpoint."""
import argparse,json
from pathlib import Path
import torch
from pcad_extended.model import build_model
from pcad_extended.inference import rollout
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.pcad_train import visual_inputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--record',type=Path,required=True,help='supervision.json; reads assets.rgb and normalization.global only')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-actions',type=int,default=128)
    a=p.parse_args();saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if saved['format']!='pcad-extended-v1.1': raise ValueError('wrong_checkpoint_format')
    cfg=saved['config'];model=build_model(cfg['model'],cfg['device'],gradient_checkpointing=False)
    result=model.load_state_dict(saved['model'],strict=False)
    if result.unexpected_keys: raise ValueError(result.unexpected_keys)
    record=json.loads(a.record.read_text())
    images={'assets':{'rgb':record['assets']['rgb']}}
    inputs=visual_inputs(load_processor(cfg['model']),images,cfg['device'])
    state,bodies=rollout(model,inputs,a.output,global_transform=record['normalization']['global'],max_actions=a.max_actions)
    print(json.dumps({'actions':state.step_index,'result_bodies':bodies}))

if __name__=='__main__':main()
