"""Final v1.1 action DDP; mechanics reused from train_unified_v1.py."""
import argparse
import json
import math
import random
import signal
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from pcad_extended import VERSION, CONTRACT
from pcad_extended.model import build_model
from pcad_extended.grammar import VOCABULARY
from pcad_extended.checkpoint import inference_payload,load_model_state
from pcad_extended.training_data import FinalRelease,Actions
from pcad_extended.sampling import action_blocks
from scripts.token_v1_distributed import Distributed,rng_state,restore_rng,audit_gradients
from models.crs_pointercad.backbone_qwen35 import load_processor


def validate_config(c):
    locked={'contract':CONTRACT,'format':VERSION,'world_size':4,'micro_batch':1,'grad_accumulation':4,
            'global_actions_per_update':16,'epochs':3,'max_action_tokens':20992,
            'lora_learning_rate':1e-5,'learning_rate':1e-4,'save_every':500,
            'validation_every':500,'vocabulary_size':1120}
    for key,value in locked.items():
        if c.get(key)!=value: raise ValueError('final_configuration_mismatch:'+key)
    if len(VOCABULARY)!=1120: raise ValueError('code_vocabulary_mismatch')
    if c.get('require_local_assets'):
        for name in ('CAD_MLLM_AOSS_MIRROR','CAD_MLLM_LOCAL_ASSET_MAP'):
            value=os.environ.get(name)
            if not value or not Path(value).is_absolute() or not Path(value).is_relative_to('/mnt/afs'):
                raise ValueError('AFS_only_training_requires:'+name)
        if not Path(os.environ['CAD_MLLM_LOCAL_ASSET_MAP']).is_file():
            raise ValueError('AFS_asset_map_missing')



def parameter_group(name):
    if 'lora_' in name: return 'lora'
    if name.startswith('point_conditioner.feature_projector.'): return 'point_feature'
    if name.startswith('point_conditioner.coordinate_projector.'): return 'point_geometry'
    return 'task'


def gradient_groups(model):
    result={k:0. for k in ('lora','point_feature','point_geometry','task')}
    for name,p in model.named_parameters():
        if p.requires_grad and p.grad is not None: result[parameter_group(name)]+=float(p.grad.float().square().sum())
    return {k:math.sqrt(v) for k,v in result.items()}


@torch.no_grad()
def validate(model,corpus,d):
    # Canonical validation only, full teacher-forced pass; no OCC/free rollout.
    saved_rng=rng_state(d.device)
    model.eval();sums=[0.]*8
    try:
        for ri,ai in corpus.actions[d.rank::d.world]:
            item,_=corpus.item(ri,ai);loss,m=model(*item)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite_validation_loss')
            values=[float(loss),float(m['value_loss']),float(m['pointer_loss']),1,
                    m['token_correct'],m['token_count'],m['pointer_correct'],m['pointer_events']]
            sums=[a+b for a,b in zip(sums,values)]
    except Exception as exc:
        error=repr(exc)
    else: error=None
    finally:
        model.train();restore_rng(saved_rng,d.device)
    errors=d.gather(error)
    if any(errors): raise RuntimeError('validation_failed:'+str(errors))
    sums=d.sum(sums)
    return {'kind':'teacher_forced_validation','actions':int(sums[3]),'loss':sums[0]/sums[3],
            'value_loss':sums[1]/sums[3],'pointer_loss':sums[2]/sums[3],
            'token_correct':int(sums[4]),'token_count':int(sums[5]),'pointer_correct':int(sums[6]),'pointer_events':int(sums[7]),'records':len(corpus.rows),'value_accuracy':sums[4]/sums[5],'pointer_positive_accuracy':sums[6]/sums[7] if sums[7] else None,
            'execution_success':None,'geometry_iou':None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    c=json.loads(a.config.read_text());validate_config(c)
    if a.smoke and a.resume: raise ValueError('smoke_is_fresh_only')
    d=Distributed();log=None;last_item=None
    try:
        if d.world!=c['world_size']: raise ValueError('four_allocated_GPUs_required')
        def prepare():
            if not a.resume and (a.output/'launch.json').exists(): raise FileExistsError('fresh_output_required')
            if not a.resume and any(a.output.glob('step-*.pt')): raise FileExistsError('existing_checkpoints_require_resume')
            a.output.mkdir(parents=True,exist_ok=True)
        d.on_zero(prepare)
        release=d.checked(lambda:FinalRelease(c['release_root'],c['training_indexes']))
        def code_identity():
            revision=os.environ.get('PCAD_CODE_COMMIT')
            if not revision:
                receipt=Path(__file__).resolve().parents[1]/'code-revision.txt'
                revision=receipt.read_text().strip() if receipt.exists() else subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip()
            if len(revision)!=40 or any(x not in '0123456789abcdef' for x in revision):
                raise ValueError('exact_code_commit_required')
            return revision
        code_commit=d.checked(code_identity)
        torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
        saved=d.checked(lambda:torch.load(a.resume,map_location='cpu',weights_only=False,mmap=True)) if a.resume else None
        if saved:
            if saved['training']['data_fingerprint']!=release.fingerprint or saved['training']['world']!=d.world or saved['training']['smoke']:
                raise ValueError('resume_data_world_or_smoke_mismatch')
            # Relocation of model/data paths is allowed; all numerical settings are fixed.
            ignored={'model','point_weights','release_root','canonical_indexes','training_indexes','train_index','val_index','test_index','smoke_selection','aoss_handoff'}
            if {k:v for k,v in c.items() if k not in ignored}!={k:v for k,v in saved['config'].items() if k not in ignored}:
                raise ValueError('resume_configuration_mismatch')
        model=d.checked(lambda:build_model(c['model'],d.device,point_weights=c['point_weights']))
        model.pointer_weight=c['lambda_pointer']
        if saved: load_model_state(model,saved)
        model.train()
        if any(p.requires_grad for p in model.point_conditioner.encoder.parameters()): raise ValueError('utonia_must_remain_frozen')
        groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and parameter_group(n)==group],
                 'lr':c['lora_learning_rate'] if group=='lora' else c['learning_rate'],'name':group}
                for group in ('lora','point_feature','point_geometry','task')]
        if any(not group['params'] for group in groups): raise ValueError('missing_trainable_group')
        optimizer=torch.optim.AdamW(groups,betas=(.9,.999),weight_decay=.01,eps=1e-8)
        processor=load_processor(c['model']);train=Actions(release,'train',processor,d.device,c['max_action_tokens'])
        val=Actions(release,'val',processor,d.device,c['max_action_tokens'])
        epoch=cursor=step=seen=0
        if saved:
            optimizer.load_state_dict(saved['optimizer']);meta=saved['training']
            epoch,cursor,seen=meta['epoch'],meta['cursor'],meta['seen'];step=saved['global_step']
            if not 0<=epoch<=3 or not 0<=cursor<=len(train.actions) or (epoch==3 and cursor):
                raise ValueError('invalid_resume_position')
            if seen!=epoch*len(train.actions)+cursor or step!=epoch*release.updates_per_epoch+math.ceil(cursor/16):
                raise ValueError('resume_exposure_accounting_mismatch')
        wrapped=d.wrap(model,unused=True)
        if saved:
            local=meta['rank_states'][d.rank];restore_rng(local['rng'],d.device)
            for name,buffer in model.named_buffers():
                if name in local['buffers']: buffer.copy_(local['buffers'][name].to(buffer.device))
        else:
            torch.manual_seed(c['seed']+d.rank);np.random.seed(c['seed']+d.rank);random.seed(c['seed']+d.rank)
        del saved
        log=d.checked(lambda:(a.output/f'metrics-{step:08d}-{time.time_ns()}.jsonl').open('x') if d.rank==0 else None)
        def emit(row):
            def write(): log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
            d.on_zero(write)
        stop_requested=False
        def stop(*_):
            nonlocal stop_requested
            stop_requested=True
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        last_checkpoint=None
        def checkpoint():
            nonlocal last_checkpoint
            local={'rng':rng_state(d.device),'buffers':{n:b.detach().cpu().clone() for n,b in model.named_buffers()
                      if not n.startswith(('backbone.','point_conditioner.encoder.'))}}
            states=d.gather(local)
            def write():
                payload=inference_payload(model,c,step)
                payload.update(optimizer=optimizer.state_dict(),scheduler=None,code_commit=code_commit,
                    training={'world':d.world,'data_fingerprint':release.fingerprint,'counts':release.counts,
                              'epoch':epoch,'cursor':cursor,'seen':seen,'skipped':0,'smoke':a.smoke,
                              'sampler':'seed_plus_epoch_full_permutation_no_drop_no_padding', 'rank_states':states})
                dest=a.output/f'step-{step:08d}.pt';tmp=dest.with_suffix('.partial')
                torch.save(payload,tmp);tmp.replace(dest)
                (a.output/'latest.json').write_text(json.dumps({'checkpoint':dest.name,'step':step,'epoch':epoch,'cursor':cursor}))
            d.on_zero(write);last_checkpoint=(step,epoch,cursor)
        gpu=d.gather({'name':torch.cuda.get_device_name(d.device),'bytes':torch.cuda.get_device_properties(d.device).total_memory})
        launch={'code_commit':code_commit,'config':c,'counts':release.counts,'data_fingerprint':release.fingerprint,'gpu_by_rank':gpu,
                'updates_per_epoch':release.updates_per_epoch,'expected_updates':3*release.updates_per_epoch,
                'resume':str(a.resume) if a.resume else None,'smoke':a.smoke,
                'trainable_parameters':{g['name']:sum(p.numel() for p in g['params']) for g in groups}}
        d.on_zero(lambda:(a.output/f'launch-{time.time_ns()}.json').write_text(json.dumps(launch,indent=2)))
        if not a.resume: d.on_zero(lambda:(a.output/'launch.json').write_text(json.dumps(launch,indent=2)))
        start=time.monotonic();stopped=False;grad_totals={g['name']:0. for g in groups}
        while epoch<3 and not stopped:
            order=list(train.actions);random.Random(c['seed']+epoch).shuffle(order)
            if a.smoke:
                # Include the longest current representation action in the real DDP startup.
                longest=max(train.actions,key=lambda x:train.rows[x[0]]['action_lengths'][x[1]])
                selected=[longest]
                for example in json.loads(Path(c['smoke_selection']).read_text()):
                    ri=next(i for i,row in enumerate(train.rows) if row['record_key']==example['record_key'])
                    pair=(ri,example['action'])
                    if pair not in selected:selected.append(pair)
                order=selected+[x for x in order if x not in selected]
            for block,per_rank,next_cursor in action_blocks(order,16,d.world,cursor):
                if d.any(stop_requested or (a.smoke and step>=2)): stopped=True;break
                optimizer.zero_grad(set_to_none=True);local=per_rank[d.rank];microsteps=max(map(len,per_rank))
                sums=[0.,0.,0.];accuracy=[0.,0.,0.,0.];tokens=0;began=time.monotonic();torch.cuda.reset_peak_memory_stats(d.device)
                for micro in range(microsteps):
                    if micro<len(local):
                        ri,ai=local[micro];last_item={'record':train.rows[ri]['record_key'],'action':ai,'step':step+1}
                        item,n=d.checked(lambda:train.item(ri,ai));last_item['positions']=n;tokens+=n
                    else:
                        d.checked(lambda:None);item=(None,)*4
                    with d.no_sync(wrapped,micro==microsteps-1):
                        loss,m=wrapped(*item)
                        if d.any(not bool(torch.isfinite(loss))): raise FloatingPointError('nonfinite_training_loss')
                        (loss*(d.world/len(block))).backward()
                    sums=[x+float(y.detach()) for x,y in zip(sums,(loss,m['value_loss'],m['pointer_loss']))]
                    accuracy=[x+m.get(k,0) for x,k in zip(accuracy,('token_correct','token_count','pointer_correct','pointer_events'))]
                    if a.smoke and item[0] is not None:
                        evidence={**last_item,'rank':d.rank,'point_tokens':item[0]['point_count'],
                                  'target_tokens':len(item[1]['value_ids']),'pointer_events':m['pointer_events'],
                                  'bank_sizes':{k:len(v) for k,v in item[2]['candidate_banks'].items()},
                                  'utonia_frozen':all(not p.requires_grad and p.grad is None for p in model.point_conditioner.encoder.parameters())}
                        if not evidence['utonia_frozen']:raise ValueError('utonia_gradient')
                        with (a.output/f'smoke-actions-rank-{d.rank}.jsonl').open('a') as evidence_log:evidence_log.write(json.dumps(evidence)+'\n')
                audit=audit_gradients(model,d) if a.smoke else None
                norms=gradient_groups(model)
                for name,n in norms.items(): grad_totals[name]+=n
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if d.any(not bool(torch.isfinite(norm))): raise FloatingPointError('nonfinite_gradient')
                optimizer.step();step+=1;cursor=next_cursor;seen+=len(block)
                reduced=d.sum([*sums,tokens,*accuracy]);times=d.gather(time.monotonic()-began)
                emit({'kind':'train','step':step,'epoch':epoch,'cursor':cursor,'seen':seen,'skipped':0,
                      'loss':reduced[0]/len(block),'value_loss':reduced[1]/len(block),'pointer_loss':reduced[2]/len(block),
                      'tokens':int(reduced[3]),'token_correct':int(reduced[4]),'token_count':int(reduced[5]),'pointer_correct':int(reduced[6]),'pointer_events':int(reduced[7]),'seconds':max(times),'actions_per_second':len(block)/max(times),
                      'gradient_norm':float(norm),'gradient_groups':norms,'gradient_audit':audit,
                      'learning_rates':{g['name']:g['lr'] for g in optimizer.param_groups},
                      'peak_bytes':d.gather(torch.cuda.max_memory_allocated(d.device))})
                if step%c['save_every']==0: checkpoint()
                if not a.smoke and step%c['validation_every']==0: emit({**validate(model,val,d),'step':step,'epoch':epoch})
            if not stopped:
                epoch+=1;cursor=0
                emit({'kind':'epoch_complete','epoch':epoch,'step':step,'seen':seen})
                checkpoint()
        if last_checkpoint!=(step,epoch,cursor): checkpoint()
        if a.smoke and (step!=2 or any(v<=0 for v in grad_totals.values())):
            raise ValueError('smoke_incomplete_or_missing_gradient_groups:'+str(grad_totals))
        if epoch==3 and not a.smoke:
            if step!=3*release.updates_per_epoch or seen!=3*len(train.actions): raise ValueError('three_epoch_accounting_mismatch')
            if step%c['validation_every']: emit({**validate(model,val,d),'step':step,'epoch':epoch})
        summary={'step':step,'epoch':epoch,'cursor':cursor,'seen':seen,'skipped':0,'complete':epoch==3 and not a.smoke,
                 'smoke':a.smoke,'invocation_seconds':time.monotonic()-start,'checkpoint':f'step-{step:08d}.pt',
                 'gradient_totals':grad_totals}
        d.on_zero(lambda:(a.output/'summary.json').write_text(json.dumps(summary,indent=2)))
        d.on_zero(lambda:(a.output/'inference.json').write_text(json.dumps({'checkpoint':summary['checkpoint'],
                    'model':c['model'],'point_weights':c['point_weights'],'training_indexes':c['training_indexes'],
                    'contract':CONTRACT},indent=2)))
    except BaseException as exc:
        # Fatal OOM/asset failures retain the last complete checkpoint; never skip.
        a.output.mkdir(parents=True,exist_ok=True)
        (a.output/f'failure-rank-{d.rank}-{time.time_ns()}.json').write_text(json.dumps({'error':repr(exc),'action':last_item}))
        raise
    finally:
        if log: log.close()
        d.close()

if __name__=='__main__': main()
