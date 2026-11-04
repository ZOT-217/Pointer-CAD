"""Unified Label/Value CE and same-step conditional Pointer CE.

All heads consume h_t before token t is fed back. A selected entity contributes
only to the embedding of that selected token, at the next causal input position.
"""
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F
from .contracts import PointerType
from .brep_bridge import FrozenCandidateKey
from .token_v1 import VERSION,decode,validate_vocabulary,make_vocabulary
from .token_v1_selection import TokenSelection, SELECTION_CONTRACT


def attach(model,vocabulary):
    validate_vocabulary(vocabulary)
    device=next(model.parameters()).device
    for name in ('grammar_head','numeric_heads','numeric_encoder','integer_head','count_head','degree_head','knot_head','loss_fn'):
        if hasattr(model,name):delattr(model,name)
    model.value_embedding=nn.Embedding(len(vocabulary),model.hidden_dim).to(device)
    model.value_head=nn.Linear(model.hidden_dim,len(vocabulary)).to(device)
    model.value_vocabulary=tuple(vocabulary);model.token_contract=VERSION
    model.numeric_heads_enabled=False;model.pointer_no_repeat=True;model.pointer_remaining_set=False
    model.pointer_random_order=False;model.gnn_candidate_context=True;model.gnn_context_scale=.1;model.gnn_feedback_mode='graph_enriched'
    model.pointer_selection_contract=SELECTION_CONTRACT
    model.pointer_feedback_include_owner=True
    return model


def create_from_step0(path,vocabulary,device,*,model_path=None):
    """Import verified fresh backbone/Native/Pointer state only; new Value paths."""
    from .backbone_qwen35 import build_model
    saved=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if saved.get('global_step')!=0 or saved.get('metadata',{}).get('initialization_id')!='pre500k-a8843bcf99455af68fb9d8cb':
        raise ValueError('requires verified fresh step-0, never a Numeric/Grammar diagnostic continuation')
    meta=saved['metadata']
    if list(vocabulary)!=make_vocabulary(meta['grammar_classes']):raise ValueError('step0 grammar and finalized vocabulary differ')
    model=build_model({x:i for i,x in enumerate(meta['grammar_classes'])},device,model_path=model_path or meta['model_path'],gradient_checkpointing=True)
    torch.manual_seed(20261103);attach(model,vocabulary)
    current=model.state_dict();shared={k:v for k,v in saved['model'].items() if k in current and not k.startswith(('value_head.','value_embedding.'))}
    incompatible=model.load_state_dict(shared,strict=False)
    required={k for k,p in model.named_parameters() if p.requires_grad and not k.startswith(('value_head.','value_embedding.'))}
    if required & set(incompatible.missing_keys):raise ValueError('step0 lacks shared trainables: '+str(required & set(incompatible.missing_keys)))
    model.initialization_metadata={'initialization_id':meta['initialization_id'],'source_step':0,'fresh_value_heads':True}
    return model


def checkpoint_payload(model,step):
    trainable={n for n,p in model.named_parameters() if p.requires_grad}
    return {'format':VERSION,'global_step':step,'vocabulary':list(model.value_vocabulary),
            'model':{n:t.detach().cpu() for n,t in model.state_dict().items() if n in trainable or not n.startswith('base_model.')},
            'metadata':{**model.initialization_metadata,'model_path':model.configured_base_model,
                        'pointer_selection_contract':SELECTION_CONTRACT,'pointer_feedback_include_owner':True}}


def load_checkpoint(saved,device,model_path=None):
    from .backbone_qwen35 import build_model
    if saved.get('format')!=VERSION:raise ValueError('architecture-incompatible checkpoint')
    if saved.get('metadata',{}).get('pointer_selection_contract') !=SELECTION_CONTRACT:
        raise ValueError('unsupported pointer selection contract')
    model=build_model({},device,model_path=model_path or saved['metadata']['model_path'],gradient_checkpointing=True)
    attach(model,saved['vocabulary']);incompatible=model.load_state_dict(saved['model'],strict=False)
    required={k for k,p in model.named_parameters() if p.requires_grad}
    if incompatible.unexpected_keys or required & set(incompatible.missing_keys):raise ValueError('incomplete unified checkpoint')
    model.initialization_metadata=saved['metadata'];return model


def native_maps(model,state,brep):
    from .model import _restore_native_buffers
    use_cuda=next(model.parameters()).device.type=='cuda'
    with torch.autocast('cuda',dtype=torch.bfloat16) if use_cuda and model.native_bf16_autocast else nullcontext():
        args=((state,),[brep] if brep is not None else None)
        if model.training and model.native_activation_checkpoint and brep is not None:
            from torch.utils.checkpoint import checkpoint
            maps=checkpoint(model._native_maps,*args,use_reentrant=False,context_fn=lambda:(nullcontext(),_restore_native_buffers(model.brep)))[0]
        else:maps=model._native_maps(*args)[0]
    # Empty prefix has no graph rows, but the GNN bank interface still has four maps.
    return (*maps,{}) if model.gnn_candidate_context and len(maps)==3 else maps


def prefix_embeddings(model,prefix,state,maps,visual_features=None):
    device=next(model.parameters()).device
    ids=torch.tensor([prefix['input_ids']],device=device)
    grid=torch.tensor(prefix['image_grid_thw'],device=device) if prefix.get('image_grid_thw') is not None else None
    embeddings,_=model._prepare_embeddings(ids,state,native_maps=maps,attention_mask=torch.ones_like(ids),
        image_grid_thw=grid,visual_features=visual_features,context_position=prefix['context_position'],visual_token_positions=prefix.get('visual_token_positions',()))
    return ids,embeddings,grid


def value_ce(model,hidden,labels,chunk=1024):
    """Bound logits memory independently of long NURBS sequences."""
    losses=[]
    for start in range(0,len(labels),chunk):
        h=hidden[start:start+chunk];y=labels[start:start+chunk]
        def loss_fn(h,y):return F.cross_entropy(model.value_head(h.to(model.value_head.weight.dtype)).float(),y,reduction='sum')
        if model.training and h.requires_grad:
            from torch.utils.checkpoint import checkpoint
            losses.append(checkpoint(loss_fn,h,y,use_reentrant=False))
        else:losses.append(loss_fn(h,y))
    return torch.stack(losses).sum()/len(labels)


def action_loss(model,prefix,payload,action_index,state,prepared_brep,*,visual_features=None,return_details=False,topology_resolver=None):
    if payload['format']!=VERSION or tuple(payload['vocabulary'])!=model.value_vocabulary:raise ValueError('token vocabulary mismatch')
    if state.action_index!=action_index:raise ValueError('future/past Native state')
    device=next(model.parameters()).device;b=payload['action_boundaries'][action_index];start,end=b['start'],b['end']
    labels=torch.tensor(payload['value_ids'][start:end],device=device)
    if not len(labels):raise ValueError('empty action')
    maps=native_maps(model,state,prepared_brep);ids,pref,grid=prefix_embeddings(model,prefix,state,maps,visual_features)
    bos=model.value_vocabulary.index('BOS');previous=torch.cat((labels.new_tensor([bos]),labels[:-1]))
    inputs=model.value_embedding(previous).unsqueeze(0);banks={};slots=[];owner_cache={}
    selection=TokenSelection(action_index,prepared_brep,topology_resolver or getattr(state,'pointer_topology_resolver',None));valid_masks=[];roles=[]
    targets={t['position']-start:t for t in payload['pointer_targets'] if t['action_index']==action_index}
    if len(targets)!=sum(t['action_index']==action_index for t in payload['pointer_targets']):raise ValueError('duplicate pointer target position')
    if set(targets)!={pos for pos,v in enumerate(labels.tolist()) if model.value_vocabulary[v].startswith('PTR_')}:
        raise ValueError('pointer targets must cover exactly the active pointer tokens')
    for pos,value_id in enumerate(labels.tolist()):
        label=model.value_vocabulary[value_id]
        if pos not in targets:
            selection.observe_label(label)
            continue
        t=targets[pos];kind=PointerType('PTR_'+t['kind'])
        if payload['entity_refs'][t['position']]!=t['target_candidate']:raise ValueError('serialized entity and pointer target differ')
        if labels[pos].item()!=model.value_vocabulary.index(kind.value):raise ValueError('wrong pointer marker')
        if kind not in banks:banks[kind]=model.candidate_view(state,kind,native_maps=maps,owner_body_cache=owner_cache)
        bank=banks[kind];expected=payload['candidate_banks'][t['candidate_bank']]
        if expected['snapshot_step']!=action_index or (state.certified_execution_id is not None and expected['execution_id']!=state.certified_execution_id):raise ValueError('candidate snapshot mismatch')
        if [entry.external_key for entry in bank]!=[FrozenCandidateKey.from_dict(c['key']) for c in expected['candidates']]:raise ValueError('Native candidate order differs')
        index=bank.external_to_index(FrozenCandidateKey.from_dict(t['target_candidate']))
        role=selection.role(label)
        valid_masks.append(selection.valid_mask(bank,role,device=device));roles.append(role)
        # Observe only AFTER constructing this slot's legal set from its prefix.
        selection.observe_pointer(label,bank,index)
        if pos+1<len(labels):inputs[:,pos+1,:]=inputs[:,pos+1,:]+model.feedback_for(kind,bank,index).to(inputs.dtype)
        slots.append((pos,kind,bank,index))
    embeddings=torch.cat((pref,inputs.to(pref.dtype)),dim=1)
    # CAD IDs are separate from text IDs; placeholders only compute mRoPE positions.
    rope_ids=torch.cat((ids,ids.new_full((1,len(labels)),ids[0,-1].item())),dim=1);mask=torch.ones_like(rope_ids)
    positions=model._vlm_position_ids(rope_ids,mask,grid)
    hidden=model._backbone_forward(embeddings,mask,positions).last_hidden_state[0,len(ids[0]):]
    value=value_ce(model,hidden,labels);pointer_losses=[];logits=[]
    for (pos,kind,bank,index),valid in zip(slots,valid_masks):
        score=model.query_heads.score(hidden[pos],bank,kind).masked_fill(~valid,-torch.inf)
        pointer_losses.append(F.cross_entropy(score.float()[None,:],labels.new_tensor([index])));logits.append(score)
    pointer=torch.stack(pointer_losses).mean() if pointer_losses else value*0
    metrics={'value':value,'pointer':pointer,'tokens':len(labels),'pointer_positions':len(slots)}
    if return_details:return value+pointer,metrics,{'hidden':hidden,'pointer_logits':logits,'inputs':inputs,'slots':slots,'selection_roles':roles,'valid_masks':valid_masks}
    return value+pointer,metrics


@torch.no_grad()
def generate_action(model,prefix,state,prepared_brep,*,visual_features=None,max_tokens=32768,topology_resolver=None,trace=None,forced_values=None):
    """Unmasked Value argmax and causal Pointer feedback.

    forced_values is evaluation-only fixed-label predicted-Pointer-prefix mode.
    Free generation callers omit it; no GT length enters the termination rule.
    trace retains emitted decisions even when generation later fails.
    """
    if model.training:raise ValueError('call eval() before generation')
    if state.certified_snapshot is None and state.active_brep_state is not None:
        state=state.clone();state.certified_snapshot=state.active_brep_state
    maps=native_maps(model,state,prepared_brep);ids,pref,grid=prefix_embeddings(model,prefix,state,maps,visual_features)
    device=ids.device;vocab=model.value_vocabulary;bos=vocab.index('BOS');feedback=model.value_embedding(torch.tensor([[bos]],device=device)).to(pref.dtype)
    all_ids=torch.cat((ids,ids[:,-1:]),1);mask=torch.ones_like(all_ids)
    output=model._backbone_forward(torch.cat((pref,feedback),1),mask,model._vlm_position_ids(all_ids,mask,grid),use_cache=True)
    cache=output.past_key_values;hidden=output.last_hidden_state[0,-1];values=[];entities=[];banks={};owner_cache={}
    selection=TokenSelection(state.action_index,prepared_brep,topology_resolver or getattr(state,'pointer_topology_resolver',None))
    for position in range(max_tokens):
        if forced_values is not None and position>=len(forced_values):
            raise ValueError("fixed-label stream ended without model action terminator")
        index=int(model.value_head(hidden.to(model.value_head.weight.dtype)).argmax()) if forced_values is None else forced_values[position]
        label=vocab[index];entity=None;role=None;top_keys=[]
        feedback=model.value_embedding(torch.tensor([[index]],device=device)).to(pref.dtype)
        if label.startswith('PTR_'):
            kind=PointerType(label)
            if kind not in banks:banks[kind]=model.candidate_view(state,kind,native_maps=maps,owner_body_cache=owner_cache)
            bank=banks[kind]
            if not len(bank):raise ValueError('predicted pointer has empty prefix bank')
            role=selection.role(label)
            scores=selection.mask_scores(model.query_heads.score(hidden,bank,kind),bank,role)
            selected=int(scores.argmax());key=bank.index_to_external(selected)
            if trace is not None:
                top_keys=[{"kind":bank.index_to_external(i).kind,"owner":bank.index_to_external(i).owner,"local_index":bank.index_to_external(i).local_index} for i in scores.topk(min(10,int(torch.isfinite(scores).sum()))).indices.tolist()]
            selection.observe_pointer(label,bank,selected)
            entity={'kind':label[4:],'owner':key.owner,'local_index':key.local_index}
            feedback=feedback+model.feedback_for(kind,bank,selected).to(feedback.dtype)[None,None,:]
        else:
            selection.observe_label(label)
        values.append(index);entities.append(entity)
        if trace is not None:trace.append({"value":index,"label":label,"entity":entity,"scope":list(role.scope) if role else None,"unique":bool(role and role.unique),"paired_face":bool(role and role.semantics=="paired" and role.kind=="FACE"),"paired_edge":bool(role and role.semantics=="paired" and role.kind=="EDGE"),"top10":top_keys})
        if label=='<em>' or (label=='<es>' and vocab.index('<results_end>') not in values):
            decode(values,entities,vocab,reference_count=0)
            return values,entities
        all_ids=torch.cat((all_ids,ids[:,-1:]),1);mask=torch.ones_like(all_ids);positions=model._vlm_position_ids(all_ids,mask,grid)
        output=model._backbone_forward(feedback,mask,positions[...,-1:] if positions is not None else None,use_cache=True,past_key_values=cache)
        cache=output.past_key_values;hidden=output.last_hidden_state[0,-1]
    raise ValueError('generation exceeded explicit token budget; sequence rejected, never truncated')
