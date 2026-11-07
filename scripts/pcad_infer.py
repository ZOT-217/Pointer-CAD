"""Single-device inference from original images and a new-representation checkpoint."""
import argparse,json
from pathlib import Path
import torch
from pcad_extended.model import build_model
from pcad_extended import CONTRACT
from pcad_extended.inputs import multimodal_inputs
from pcad_extended.inference import rollout
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.pcad_train import visual_inputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--record',type=Path,required=True,help='supervision.json; reads RGB/point assets and inverse-transform sidecar only')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-actions',type=int,default=128)
    a=p.parse_args();saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if saved['format']!='pcad-extended-v1.1' or saved.get('contract')!=CONTRACT: raise ValueError('wrong_checkpoint_format')
    cfg=saved['config'];model=build_model(cfg['model'],cfg['device'],gradient_checkpointing=False,point_weights=cfg.get('point_weights'))
    result=model.load_state_dict(saved['model'],strict=False)
    required={n for n,p in model.named_parameters() if p.requires_grad}
    if result.unexpected_keys or required.intersection(result.missing_keys):
        raise ValueError('incomplete_checkpoint_trainable_state')
    record=json.loads(a.record.read_text())
    images={k:v for k,v in record.items() if k in ('record_key','source','identity')}
    images['assets']={k:v for k,v in record['assets'].items() if k in ('rgb','pointcloud_surface')}
    inputs=(multimodal_inputs if cfg.get('point_weights') else visual_inputs)(load_processor(cfg['model']),images,cfg['device'])
    state,bodies=rollout(model,inputs,a.output,global_transform=record['normalization']['global'],max_actions=a.max_actions)
    print(json.dumps({'actions':state.step_index,'result_bodies':bodies}))

if __name__=='__main__':main()
