"""Action-level unified-token DDP. Explicit oversized slots; exact resumable order."""
import argparse,json,random,time,signal,hashlib
from pathlib import Path
import torch
from scripts.token_v1_distributed import Distributed,rng_state,restore_rng,audit_gradients
from scripts.pointer_v05_ddp import ActionLossModule,action_blocks,global_loss_factor
from models.crs_pointercad.token_v1_model import create_from_step0,load_checkpoint,checkpoint_payload,action_loss
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.token_v1 import VERSION
from scripts.unified_local_compiled import read_compiled


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',type=Path);a=ap.parse_args();c=json.loads(a.config.read_text());d=Distributed();corpus=None;log=None
    try:
        if d.world!=c['world_size'] or c['global_actions_per_update']%d.world:raise ValueError('world/global-batch mismatch')
        def prepare_output():
            if not a.resume and a.output.exists():raise FileExistsError('fresh trajectory needs new output; use --resume')
            a.output.mkdir(parents=True,exist_ok=True)
        d.on_zero(prepare_output)
        def inputs():
            if c.get('format')!=VERSION:raise ValueError('training config token contract mismatch')
            root=Path(c['compiled_train']);receipt=json.loads((root/'complete.json').read_text())
            if receipt['format']!=VERSION:raise ValueError('wrong supervision architecture')
            if c.get('production') and (receipt['mode']!='production' or (receipt['records'],receipt['actions'])!=(41285,500018)):raise ValueError('full canonical new supervision required')
            rows=[json.loads(l) for l in (root/'records.jsonl').read_text().splitlines()]
            p=read_compiled(root/rows[0]['path'])
            if len(p['supervision']['vocabulary'])!=c.get('vocabulary_size'):raise ValueError('training config vocabulary dimension mismatch')
            return p['supervision']['vocabulary'],hashlib.sha256((root/'records.jsonl').read_bytes()).hexdigest()
        vocabulary,data_hash=d.checked(inputs);torch.manual_seed(c['seed']);random.seed(c['seed'])
        saved=d.checked(lambda:torch.load(a.resume,map_location='cpu',weights_only=False,mmap=True)) if a.resume else None
        if saved:
            meta=saved['training']
            if meta['world']!=d.world or meta['data_hash']!=data_hash:raise ValueError('resume world/data differs')
            for k in ('seed','global_actions_per_update','max_action_tokens','epochs','learning_rate','lora_learning_rate'):
                if meta['config'][k]!=c[k]:raise ValueError('resume config differs: '+k)
            model=d.checked(lambda:load_checkpoint(saved,d.device,c['model']))
        else:model=d.checked(lambda:create_from_step0(c['initialization'],vocabulary,d.device,model_path=c['model']))
        if tuple(vocabulary)!=model.value_vocabulary:raise ValueError('checkpoint vocabulary differs')
        model.native_activation_checkpoint=True;model.train();model.base_model.model.visual.eval()
        groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and ('lora_' in n)==lora],
                 'lr':c['lora_learning_rate'] if lora else c['learning_rate'],'name':'lora' if lora else 'task'} for lora in (False,True)]
        optimizer=torch.optim.AdamW(groups,weight_decay=.01,eps=1e-8)
        sums={'value':0.,'pointer':0.}
        def measured(*args,**kwargs):
            loss,metrics=action_loss(*args,**kwargs)
            for k in sums:sums[k]+=float(metrics[k].detach())
            return loss,metrics
        wrapper=ActionLossModule(model,loss_fn=measured,dummy_anchor='value_head.weight');wrapped=d.wrap(wrapper,unused=True)
        processor=load_processor(c['model']);corpus=d.checked(lambda:CompiledActions(c['compiled_train'],processor,model,a.output/f'cache/rank-{d.rank}',c['max_action_tokens'],topology_root=c.get('pointer_topology_root')))
        if c.get('smoke_actions'):
            if c.get('production'):raise ValueError('production cannot use smoke subset')
            selected=[tuple(x) for x in c['smoke_actions']]
            if not set(selected)<=set(corpus.actions):raise ValueError('smoke action outside compiled cohort')
            corpus.actions=selected
        epoch=cursor=step=seen=trained=skipped=0
        if saved:
            optimizer.load_state_dict(saved['optimizer']);epoch=meta['epoch'];cursor=meta['cursor'];step=saved['global_step'];seen=meta['seen'];trained=meta['trained'];skipped=meta['skipped']
            local=meta['rank_states'][d.rank];restore_rng(local['rng'],d.device)
            for name,buffer in model.named_buffers():
                if name in local['buffers']:buffer.copy_(local['buffers'][name].to(buffer.device))
        else:torch.manual_seed(c['seed']+d.rank);random.seed(c['seed']+d.rank)
        del saved
        log=d.checked(lambda:(a.output/f'metrics-{step:08d}-{time.time_ns()}.jsonl').open('x') if d.rank==0 else None)
        stop_requested=False
        def stop(*_):
            nonlocal stop_requested
            stop_requested=True
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        last_checkpoint=None
        def checkpoint():
            nonlocal last_checkpoint
            if last_checkpoint==(step,epoch,cursor):return
            local={'rng':rng_state(d.device),'buffers':{n:b.detach().cpu().clone() for n,b in model.named_buffers() if not n.startswith('base_model.')}}
            rank_states=d.gather(local)
            def write():
                p=checkpoint_payload(model,step);p['optimizer']=optimizer.state_dict();p['training']={'config':c,'world':d.world,'data_hash':data_hash,'epoch':epoch,'cursor':cursor,'seen':seen,'trained':trained,'skipped':skipped,'rank_states':rank_states}
                dest=a.output/f'step-{step:08d}.pt';tmp=dest.with_suffix('.partial');torch.save(p,tmp);tmp.replace(dest)
            d.on_zero(write);last_checkpoint=(step,epoch,cursor)
        gpu=d.gather({'name':torch.cuda.get_device_name(d.device),'bytes':torch.cuda.get_device_properties(d.device).total_memory})
        d.on_zero(lambda:(a.output/'launch.json').write_text(json.dumps({'config':c,'data_hash':data_hash,'gpu_by_rank':gpu,'contract':VERSION,'resume':str(a.resume) if a.resume else None},indent=2)))
        start=time.monotonic();stopped=False;gradient_totals={'value':0.,'pointer':0.,'gnn':0.,'lora':0.}
        while epoch<c['epochs'] and not stopped:
            order=list(corpus.actions);random.Random(c['seed']+epoch).shuffle(order)
            for block,per_rank,next_cursor in action_blocks(order,c['global_actions_per_update'],d.world,cursor):
                if d.any(stop_requested or step>=c.get('max_steps',10**12) or time.monotonic()-start>c['budget_seconds']):stopped=True;break
                optimizer.zero_grad(set_to_none=True);sums.update(value=0.,pointer=0.);local=per_rank[d.rank];loss_sum=0.;events=[];ntrained=ntokens=0;began=time.monotonic();prepare_seconds=0.;microsteps=max(map(len,per_rank))
                for micro in range(microsteps):
                    prepare_began=time.monotonic()
                    if micro<len(local):
                        ri,ai=local[micro];item,n=d.checked(lambda:corpus.item(ri,ai,rank=d.rank,epoch=epoch,step=step+1))
                        if corpus.last_skip is not None:events.append(corpus.last_skip)
                        else:ntrained+=1;ntokens+=n
                    else:d.checked(lambda:None);item=(None,)*6
                    prepare_seconds+=time.monotonic()-prepare_began
                    with d.no_sync(wrapped,micro==microsteps-1):
                        loss=wrapped(*item)
                        if d.any(not bool(torch.isfinite(loss))):raise FloatingPointError('nonfinite loss')
                        (loss*global_loss_factor(d.world,len(block))).backward()
                    loss_sum+=float(loss.detach())
                audit=audit_gradients(wrapper,d) if c.get('audit_gradients') else None
                if c.get('audit_gradients'):
                    for name,p in model.named_parameters():
                        if p.grad is None:continue
                        group='lora' if 'lora_' in name else 'value' if name.startswith(('value_head.','value_embedding.')) else 'pointer' if name.startswith('query_heads.') else 'gnn' if name.startswith('brep.graph_encoder.') else None
                        if group:gradient_totals[group]+=float(p.grad.float().square().sum())
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if d.any(not bool(torch.isfinite(norm))):raise FloatingPointError('nonfinite gradient')
                optimizer.step();model.query_heads.clamp_parameters();step+=1;cursor=next_cursor;seen+=len(block)
                total_loss,ntr,nsk,ntok,val,ptr=d.sum([loss_sum,ntrained,len(events),ntokens,sums['value'],sums['pointer']]);trained+=int(ntr);skipped+=int(nsk)
                if ntr+nsk!=len(block):raise ValueError('action accounting differs')
                skips=[e for rank_events in d.gather(events) for e in rank_events]
                timings=d.gather({'step':time.monotonic()-began,'prepare_sync':prepare_seconds})
                event={'step':step,'epoch':epoch,'cursor':cursor,'seen':seen,'trained':trained,'skipped':skipped,'skip_events':skips,'loss':total_loss/len(block),'value':val/len(block),'pointer':ptr/len(block),'tokens':ntok,'seconds':max(t['step'] for t in timings),'prepare_sync_seconds':max(t['prepare_sync'] for t in timings),'gradient_norm':float(norm),'gradient_audit':audit,'peak_bytes':d.gather(torch.cuda.max_memory_allocated(d.device))}
                def emit():log.write(json.dumps(event)+'\n');log.flush();print(json.dumps(event),flush=True)
                d.on_zero(emit)
                if step%c['save_every']==0:checkpoint()
            if not stopped:epoch+=1;cursor=0
        checkpoint()
        gradient_totals=dict(zip(gradient_totals,d.sum(list(gradient_totals.values()))))
        if c.get('audit_gradients') and (step!=c['max_steps'] or any(v<=0 for v in gradient_totals.values())):raise ValueError('smoke incomplete or missing gradient groups: '+str(gradient_totals))
        d.on_zero(lambda:(a.output/'summary.json').write_text(json.dumps({'step':step,'trained':trained,'skipped':skipped,'gradient_totals':gradient_totals},indent=2)))
    finally:
        if log:log.close()
        if corpus:corpus.close()
        d.close()
if __name__=='__main__':main()
