"""Val-only evaluation; independent of optimizer/DDP. No Test-based selection.

Full teacher-forced retrieval is separated from fixed-label predicted Pointer
prefixes and free Label/Value generation on a frozen subset. Failures remain in
all denominators. Execution success is never inferred from grammar/topology.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import nullcontext
import torch
from models.crs_pointercad.token_v1_model import action_loss,generate_action,load_checkpoint
from models.crs_pointercad.token_v1_data import CompiledActions
from models.crs_pointercad.token_v1 import VERSION
from models.crs_pointercad.backbone_qwen35 import load_processor

def bank_bucket(n):
    return '<=100' if n<=100 else '101-1000' if n<=1000 else '1001-10000' if n<=10000 else '>10000'
def key(x):return (x['kind'],x['owner'],x['local_index'])
def selection_metrics(gt,pred,completed=True):
    """Micro P/R and macro exact set; include missed/extra predicted lists."""
    truth=defaultdict(list);guess=defaultdict(list)
    for rows,dest in ((gt,truth),(pred,guess)):
        for r in rows:
            if r['unique']:dest[tuple(r['scope'])].append(key(r['entity']))
    counts=Counter()
    for scope in truth.keys()|guess.keys():
        g,p=truth[scope],guess[scope];gs,ps=set(g),set(p)
        counts.update(lists=1,gt_cardinality=len(g),predicted_cardinality=len(p),intersection=len(gs&ps),gt_unique=len(gs),predicted_unique=len(ps),duplicates=len(p)-len(ps),exact_sets=int(completed and gs==ps))
    return dict(counts)

def ratios(c):
    c=dict(c)
    pairs={'value_ce':('value_loss_sum','tokens'),'value_accuracy':('value_correct','tokens'),
      'pointer_ce':('pointer_loss_sum','pointers'),'hit1':('hit1_count','pointers'),'hit5':('hit5_count','pointers'),'hit10':('hit10_count','pointers'),
      'correct_body_hit1':('body_hit1_count','pointers'),'correct_body_hit5':('body_hit5_count','pointers'),'correct_body_hit10':('body_hit10_count','pointers'),
      'precision':('intersection','predicted_unique'),'recall':('intersection','gt_unique'),'exact_set_accuracy':('exact_sets','lists'),
      'duplicate_rate':('duplicates','predicted_cardinality'),'mean_predicted_cardinality':('predicted_cardinality','lists'),'mean_gt_cardinality':('gt_cardinality','lists'),
      'edge_face_pair_validity':('valid_pairs','attempted_pairs'),'missing_adjacency_rate':('missing_adjacency','attempted_pairs')}
    for name,(n,d) in pairs.items():
        if d in c and n in c:c[name]=c.get(n,0)/c[d] if c[d] else None
    return c

def summarize(groups):return {k:ratios(v) for k,v in groups.items()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda');ap.add_argument('--limit-actions',type=int);a=ap.parse_args()
    cfg=json.loads(a.config.read_text());root=Path(cfg['compiled_val']);done=json.loads((root/'complete.json').read_text())
    if done['format']!=VERSION or done['records']!=768 or done['actions']!=13811 or done['failed']:raise ValueError('requires complete canonical Val')
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True);checkpoint_step=saved.get('global_step');model=load_checkpoint(saved,torch.device(a.device),model_path=cfg['model_path']).eval();del saved
    corpus=CompiledActions(root,load_processor(model.configured_base_model),model,a.output/'cache',cfg['max_action_tokens'],topology_root=cfg['pointer_topology_root'])
    if any(r.get('split') not in ('val','validation') for r in corpus.rows):raise ValueError('non-Val input')
    subset=json.loads(Path(cfg['free_subset']).read_text());fixed={(r['record_key'],r['action']) for r in subset['actions']}
    groups=defaultdict(Counter);modes={m:defaultdict(Counter) for m in ('predicted_pointer_prefix_fixed_labels','free_label_value')};errors=[];actions=corpus.actions[:a.limit_actions] if a.limit_actions else corpus.actions
    def report():
        return {'format':VERSION,'checkpoint':a.checkpoint,'checkpoint_global_step':checkpoint_step,'learned_performance_evidence':bool(checkpoint_step and checkpoint_step>0),'protocol':'GT-prefix conditional retrieval; fixed-label predicted Pointer prefixes use GT labels/cardinality; free generation receives no GT labels/cardinality; CAD execution not measured',
          'bounded':a.limit_actions is not None,'teacher_forced':summarize(groups),'generation':{m:summarize(g) for m,g in modes.items()},'errors':errors,'cad_execution_success':None,'free_subset':subset,'actions_requested':len(actions)}
    try:
      with (a.output/'actions.jsonl').open('w') as log,torch.inference_mode():
        for ri,ai in actions:
            row=corpus.rows[ri];source=row['source'];base=['all','source/'+source];entry={'record_key':row['record_key'],'action':ai}
            try:
                item,n=corpus.item(ri,ai);prefix,payload,_,state,brep,visual=item
                if prefix is None:raise ValueError('oversized validation action; not truncated')
                b=payload['action_boundaries'][ai];labels=payload['value_ids'][b['start']:b['end']];vocab=payload['vocabulary'];op=next((vocab[x] for x in labels if vocab[x].startswith('<s') and vocab[x] not in ('<sp>','<sl>','<sx>')), 'unknown');base+=['operation/'+op]
                with torch.autocast('cuda',dtype=torch.bfloat16) if a.device.startswith('cuda') else nullcontext():
                    _,met,d=action_loss(model,prefix,payload,ai,state,brep,visual_features=visual,return_details=True)
                correct=0
                for start in range(0,len(labels),1024):
                    logits=model.value_head(d['hidden'][start:start+1024].to(model.value_head.weight.dtype))
                    correct+=int((logits.argmax(-1)==torch.tensor(labels[start:start+1024],device=logits.device)).sum())
                vc={'actions':1,'tokens':len(labels),'value_loss_sum':float(met['value'])*len(labels),'value_correct':correct}
                for g in base:groups[g].update(vc)
                gt=[];conditional=[];pair_attempts=0
                for slot,score,role in zip(d['slots'],d['pointer_logits'],d['selection_roles']):
                    pos,kind,bank,target=slot;target_key=bank.index_to_external(target);best=score.topk(min(10,len(bank))).indices.tolist()
                    body=[i for i,e in enumerate(bank) if e.external_key.owner==target_key.owner];bs=score[body];bodybest=[body[j] for j in bs.topk(min(10,len(body))).indices.tolist()]
                    pc={'pointers':1,'pointer_loss_sum':float(torch.nn.functional.cross_entropy(score.float()[None],torch.tensor([target],device=score.device)))}
                    for k in (1,5,10):pc['hit'+str(k)+'_count']=int(target in best[:k]);pc['body_hit'+str(k)+'_count']=int(target in bodybest[:k])
                    paired=role.semantics=='paired' and role.kind=='FACE';pc.update(attempted_pairs=int(paired),valid_pairs=int(paired),missing_adjacency=0);pair_attempts+=paired
                    for g in base+['bank/'+bank_bucket(len(bank)), 'selection/single' if role.semantics=='single' else 'selection/paired_face' if paired else 'selection/multi']:groups[g].update(pc)
                    picked=bank.index_to_external(int(score.argmax()))
                    conditional.append({'entity':{'kind':picked.kind,'owner':picked.owner,'local_index':picked.local_index},'scope':list(role.scope),'unique':role.unique})
                    gt.append({'entity':payload['entity_refs'][b['start']+pos],'scope':list(role.scope),'unique':role.unique,'position':pos})
                for g in base:groups[g].update(selection_metrics(gt,conditional))
                entry['teacher_forced']='ok'
                del d
                if (row['record_key'],ai) in fixed:
                    for mode in modes:
                        trace=[];error=None
                        try:
                            with torch.autocast('cuda',dtype=torch.bfloat16) if a.device.startswith('cuda') else nullcontext():
                                generate_action(model,prefix,state,brep,visual_features=visual,max_tokens=cfg['free_max_tokens'],trace=trace,forced_values=labels if mode=='predicted_pointer_prefix_fixed_labels' else None)
                        except Exception as e:error=repr(e)
                        c=selection_metrics(gt,trace,error is None);valid=sum(t['paired_face'] for t in trace);attempted=sum(t['paired_edge'] for t in trace);missing=int(bool(error and ('adjacency' in error or 'adjacent FACE' in error)))
                        c.update(actions=1,completed=int(error is None),failed=int(error is not None),valid_pairs=valid,attempted_pairs=attempted,missing_adjacency=missing)
                        if mode=='predicted_pointer_prefix_fixed_labels':
                            c['pointers']=len(gt)
                            for target in gt:
                                emitted=trace[target['position']] if target['position']<len(trace) else {}
                                for k in (1,5,10):c['hit'+str(k)+'_count']=c.get('hit'+str(k)+'_count',0)+int(target['entity'] in emitted.get('top10',[])[:k])
                        for g in base:modes[mode][g].update(c)
                        entry[mode]={'metrics':c,'error':error,'emitted_tokens':len(trace),'trace':trace}
            except Exception as e:
                entry['error']=repr(e);errors.append(entry.copy())
                for g in base:
                    groups[g].update(failed_actions=1,missing_adjacency=int('adjacency' in repr(e) or 'adjacent FACE' in repr(e)),attempted_pairs=int('adjacency' in repr(e) or 'adjacent FACE' in repr(e)))
            log.write(json.dumps(entry)+'\n');log.flush()
            if (len(errors)+groups['all']['actions'])%100==0:(a.output/'report.json').write_text(json.dumps(report(),indent=2))
        (a.output/'report.json').write_text(json.dumps(report(),indent=2));print(json.dumps({'actions':groups['all']['actions'],'failures':len(errors)}))
    finally:corpus.close()
    if errors:raise SystemExit(2)
if __name__=='__main__':main()
