"""Qwen3.5 + one Label/Value head + one 128D Pointer head."""
import json
from contextlib import contextmanager, nullcontext
from torch.utils.checkpoint import checkpoint
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .grammar import VOCABULARY,TOKEN_ID,parse,tokens_from_ids,stream,align_pointers,pointer_selections,bank_name,BANK_KINDS
from .numeric import dequantize


def key_string(key): return (key['kind'],key['owner'],key['local_index'])

def sigmoid_contrastive(scores,positive_indices):
    scores=scores.float();positive=torch.zeros_like(scores,dtype=torch.bool)
    positive[positive_indices]=True
    return -torch.where(positive,F.logsigmoid(scores),F.logsigmoid(-scores)).mean()


@contextmanager
def restore_native_buffers(module):
    # Same non-reentrant BN preservation as models/crs_pointercad/model.py.
    saved = {name: value.detach().clone() for name, value in module.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, value in module.named_buffers():
                value.copy_(saved[name])


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from models.brep_embed import UVNetSurfaceEncoder,UVNetCurveEncoder,UVNetGraphEncoder,Fuse
        self.surface=UVNetSurfaceEncoder(8,128);self.curve=UVNetCurveEncoder(12,128)
        self.fuse=Fuse(128);self.graph=UVNetGraphEncoder(128,128,self.fuse,128)
        self.face_projection=nn.Linear(256,128);self.edge_projection=nn.Linear(256,128)
        self.body_projection=nn.Linear(256,128);self.loop_projection=nn.Sequential(nn.Linear(129,128),nn.GELU())
        self.profile_projection=nn.Linear(140,128)
        self.parameter_encoder=nn.Sequential(nn.Linear(12,128),nn.GELU(),nn.Linear(128,128))
        self.reference_type=nn.Embedding(3,128);self.role_projection=nn.Linear(3,128,bias=False)
    def _tensor(self,value): return torch.as_tensor(value,device=self.body_projection.weight.device,dtype=torch.float32)
    def _curve(self,values):
        if len(values)==1: return self.curve(torch.cat((values,values),0))[:1]
        return self.curve(values)
    def parameters_embedding(self,values,kind=0,roles=()):
        if len(values)>12: raise ValueError('parameter_arity')
        padded=self._tensor([*values,*([0.]*(12-len(values)))])
        flags=self._tensor([float(role in roles) for role in ('construction','feature_input','projected')])
        return self.parameter_encoder(padded)+self.reference_type.weight[kind]+self.role_projection(flags)
    def forward(self,root,snapshot):
        import dgl
        if snapshot.get('parameter_candidates'):
            raise ValueError('legacy_datum_snapshot_requires_strict_reencoding')
        for kind,bank in snapshot.get('candidate_banks',{}).items():
            if kind not in BANK_KINDS or any(k['kind']!=kind for k in bank):
                raise ValueError('strict_typed_candidate_bank_required')
        root=Path(root);embeddings={}
        for owner in snapshot['owners']:
            block=owner['block'];meta=json.loads((root/f'{block}.json').read_text())
            with np.load(root/f'{block}.npz',allow_pickle=False) as data:
                faces=self._tensor(data['face_features']);edges=self._tensor(data['edge_features']);loose=self._tensor(data['loose_edge_features'])
            if not len(faces): raise ValueError('body_without_face_features')
            pairs=meta['face_adjacency'];src=[p[0] for p in pairs]+[p[1] for p in pairs];dst=[p[1] for p in pairs]+[p[0] for p in pairs]
            graph=dgl.graph((src,dst),num_nodes=len(faces),device=faces.device)
            face=self.surface(torch.cat((faces,faces),0))[:1] if len(faces)==1 else self.surface(faces)
            edge=self._curve(torch.cat((edges,edges),0)) if len(edges) else face.new_empty((0,128))
            if len(edges): edge=self.fuse(graph,edge)
            # Existing GNN BatchNorm needs two rows for a singleton graph.
            if len(faces)==1:
                graph=dgl.batch([graph,graph]);ge,gf=self.graph(graph,torch.cat((face,face),0),torch.cat((edge,edge),0));gf=gf[:1];ge=ge[:len(edge)]
            else: ge,gf=self.graph(graph,face,edge)
            ff=self.face_projection(torch.cat((face,gf),-1))
            ee=self.edge_projection(torch.cat((edge,ge),-1))[:len(edges)]
            for k,v in zip(meta['keys'][0],ff): embeddings[key_string(k)]=v
            for k,v in zip(meta['keys'][1],ee): embeddings[key_string(k)]=v
            if len(loose):
                ll=self._curve(loose)
                context=gf.mean(0).expand(len(ll),-1)
                for k,v in zip(meta['keys'][2],self.edge_projection(torch.cat((ll,context),-1))): embeddings[key_string(k)]=v
            # Complete 128D Face/GNN vectors, no 128→64 slicing.
            embeddings[('BODY',owner['owner'],0)]=self.body_projection(torch.cat((ff.mean(0),ff.max(0).values)))
        declared_path=root/f"declared-{snapshot['step_index']:06d}.npz"
        if snapshot['profiles'] or snapshot['references']:
            with np.load(declared_path,allow_pickle=False) as data:
                names=list(data.files)
                curve_embeddings=self._curve(self._tensor(np.stack([data[n] for n in names]))) if names else None
                curves=dict(zip(names,curve_embeddings)) if names else {}
            for pid,p in snapshot['profiles'].items():
                loops=[]
                for l in p['loops']:
                    pooled=torch.stack([curves[n] for n in l['curves']]).mean(0)
                    loops.append(self.loop_projection(torch.cat((pooled,self._tensor([float(l['outer'])])))))
                embeddings[('PROFILE',pid,0)]=self.profile_projection(torch.cat((torch.stack(loops).mean(0),self._tensor(p['frame']))))
            for rid,r in snapshot['references'].items():
                if 'curve' in r:
                    v=curves[r['curve']]+self.reference_type.weight[2]+self.role_projection(self._tensor([float(k in r['roles']) for k in ('construction','feature_input','projected')]))
                else: v=self.parameters_embedding(r['parameters'],0 if r['type']=='Point3D' else 1,r['roles'])
                embeddings[('SKETCH_REFERENCE',rid,0)]=v
        return embeddings


class PCADModel(nn.Module):
    def __init__(self,backbone,pointer_weight=1.):
        super().__init__();self.pointer_weight=pointer_weight;self.backbone=backbone;hidden=backbone.config.text_config.hidden_size
        self.geometry=GeometryEncoder();self.value_embedding=nn.Embedding(len(VOCABULARY),hidden)
        self.value_head=nn.Linear(hidden,len(VOCABULARY));self.pointer_head=nn.Linear(hidden,128,bias=False)
        self.feedback=nn.Linear(128,hidden,bias=False);self.context_projection=nn.Linear(128,hidden,bias=False)
        self.start_embedding=nn.Parameter(torch.zeros(hidden));self.log_tau=nn.Parameter(torch.tensor(np.log(1/.07),dtype=torch.float32))
    def train(self, mode=True):
        super().train(mode)
        if hasattr(self.backbone, 'model'): self.backbone.model.visual.eval()
        return self

    def forward(self, inputs=None, payload=None, snapshot=None, native_root=None):
        # All trainable computation must be inside DDP.forward, including tails.
        if inputs is None:
            zero = self.value_head.weight.reshape(-1)[0] * 0.
            return zero, {'value_loss': zero.detach(), 'pointer_loss': zero.detach(), 'pointer_events': 0}
        return self.action_loss(inputs, payload, snapshot, native_root)

    def score(self,hidden,candidates):
        query=F.normalize(self.pointer_head(hidden.to(self.pointer_head.weight.dtype)),dim=-1)
        return F.normalize(candidates,dim=-1)@query*self.log_tau.exp().clamp(max=100)
    def prefix(self,inputs,geometry):
        ids=inputs['input_ids'];embedding=self.backbone.get_input_embeddings()(ids)
        mask=ids==self.backbone.config.image_token_id
        if mask.any():
            visual=self.backbone.model.visual
            with torch.no_grad(): features=visual(inputs['pixel_values'].to(next(visual.parameters()).dtype),grid_thw=inputs['image_grid_thw']).pooler_output
            if mask.sum()!=len(features): raise ValueError('visual_prefix_alignment')
            embedding=embedding.masked_scatter(mask.unsqueeze(-1).expand_as(embedding),features.to(embedding.dtype).flatten())
        if hasattr(self, 'point_conditioner'):
            if 'point_cloud' not in inputs: raise ValueError('required_point_cloud_missing')
            result = self.point_conditioner([inputs['point_cloud']])
            tokens = result.embeddings[0, result.mask[0]]
            start, count = inputs['point_start'], inputs['point_count']
            if count != len(tokens) or start + count != ids.shape[1] - 1:
                raise ValueError('point_prefix_alignment')
            embedding = embedding.clone()
            embedding[:, start:start+count] = tokens.to(embedding.dtype)
        if geometry:
            embedding=embedding.clone();embedding[:,-1]+=self.context_projection(torch.stack(list(geometry.values())).mean(0)).to(embedding.dtype)
        return embedding
    def action_loss(self,inputs,payload,snapshot,native_root,return_details=False):
        from models.crs_pointercad.backbone_qwen35 import position_ids,language_forward
        keys=pointer_selections(payload['value_ids'],payload['pointer_values'])
        _,events=parse(tokens_from_ids(payload['value_ids']),keys,terminal=payload['operation']=='End')
        device=self.value_head.weight.device;labels=torch.tensor(payload['value_ids'],device=device)
        if self.training and getattr(self, 'native_activation_checkpoint', False):
            geometry=checkpoint(self.geometry,native_root,snapshot,use_reentrant=False,
                context_fn=lambda:(nullcontext(),restore_native_buffers(self.geometry)))
        else:
            geometry=self.geometry(native_root,snapshot)
        pref=self.prefix(inputs,geometry)
        previous=torch.cat((self.start_embedding[None,:],self.value_embedding(labels[:-1])),0);slots=[]
        for event in events:
            bank_keys=snapshot['candidate_banks'][bank_name(event['slot'],event['field'])];bank=torch.stack([geometry[key_string(k)] for k in bank_keys]);target=bank_keys.index(event['key']);pos=event['position']
            if pos+1<len(labels):
                previous=previous.clone();previous[pos+1]+=self.feedback(bank[target])
            positive_indices=[bank_keys.index(k) for k in event['positive_keys']]
            slots.append((pos,bank,target,positive_indices))
        embeddings=torch.cat((pref,previous[None].to(pref.dtype)),1)
        ids=torch.cat((inputs['input_ids'],inputs['input_ids'][:,-1:].expand(1,len(labels))),1);mask=torch.ones_like(ids)
        positions=position_ids(self.backbone,ids,mask,inputs.get('image_grid_thw'))
        h=language_forward(self.backbone,embeddings,mask,positions).last_hidden_state[0,-len(labels):]
        logits=self.value_head(h.to(self.value_head.weight.dtype)).float()
        value=F.cross_entropy(logits,labels)
        pointer_scores=[self.score(h[pos],bank) for pos,bank,target,positive in slots]
        pointer_losses=[sigmoid_contrastive(scores,slot[3]) for scores,slot in zip(pointer_scores,slots)]
        pointer=torch.stack(pointer_losses).sum() if pointer_losses else value*0
        details={'value_loss':value,'pointer_loss':pointer,'pointer_events':len(slots),
                 'token_correct':int((logits.detach().argmax(-1)==labels).sum()),'token_count':len(labels),
                 'pointer_correct':sum(int(scores.detach().argmax()) in slot[3] for scores,slot in zip(pointer_scores,slots))}
        if return_details: details.update(inputs=previous,geometry=geometry,slots=slots)
        return value+self.pointer_weight*pointer,details

    @torch.no_grad()
    def generate(self,inputs,snapshot,native_root,max_tokens=8192):
        """Free values and free pointer choices; same parser derives all slots."""
        from models.crs_pointercad.backbone_qwen35 import position_ids,language_forward
        if self.training: raise ValueError('generation_requires_eval')
        if self.training and getattr(self, 'native_activation_checkpoint', False):
            geometry=checkpoint(self.geometry,native_root,snapshot,use_reentrant=False,
                context_fn=lambda:(nullcontext(),restore_native_buffers(self.geometry)))
        else:
            geometry=self.geometry(native_root,snapshot)
        pref=self.prefix(inputs,geometry);ids=[];selections={};gen=None;decision=None
        inputs_so_far=[self.start_embedding];result=None
        for position in range(max_tokens):
            # Full prefix is deliberately used here; no cache migration machinery.
            embeddings=torch.cat((pref,torch.stack(inputs_so_far)[None].to(pref.dtype)),1)
            rope_ids=torch.cat((inputs['input_ids'],inputs['input_ids'][:,-1:].expand(1,len(inputs_so_far))),1);mask=torch.ones_like(rope_ids)
            h=language_forward(self.backbone,embeddings,mask,position_ids(self.backbone,rope_ids,mask,inputs.get('image_grid_thw'))).last_hidden_state[0,-1]
            token_id=int(self.value_head(h.to(self.value_head.weight.dtype)).argmax());token=tokens_from_ids([token_id])[0]
            if gen is None:
                gen=stream(terminal=token=='<em>');decision=next(gen)
            while decision.category=='peek': decision=gen.send(token)
            if decision.category=='numeric': value=dequantize(token,decision.slot)
            elif token in decision.choices: value=token
            else: raise ValueError('generated_invalid_grammar:'+str(token))
            ids.append(token_id);feedback=self.value_embedding.weight[token_id]
            try:
                decision=gen.send(value)
                if decision.category=='pointer':
                    bank_keys=snapshot['candidate_banks'][bank_name(decision.slot,decision.field)]
                    if not bank_keys: raise ValueError('generated_empty_bank:'+decision.slot)
                    bank=torch.stack([geometry[key_string(k)] for k in bank_keys]);index=int(self.score(h,bank).argmax());selected=bank_keys[index]
                    selections[position]=selected
                    feedback=feedback+self.feedback(bank[index])
                    decision=gen.send(selected)
            except StopIteration as done:
                result=done.value;break
            inputs_so_far.append(feedback)
        if result is None: raise ValueError('generation_token_limit')
        return ids,align_pointers(ids,selections),result


def build_model(path,device='cpu',gradient_checkpointing=True,point_weights=None):
    from models.crs_pointercad.backbone_qwen35 import load_qwen35,inject_lora
    backbone=load_qwen35(path,dtype=torch.bfloat16)
    inject_lora(backbone,rank=8,alpha=32,dropout=0.,language=True,vision=False)
    # The pretrained text-vocabulary head is unused; there are only two CAD heads.
    if hasattr(backbone,'lm_head'): del backbone.lm_head
    if gradient_checkpointing: backbone.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model=PCADModel(backbone)
    model.native_activation_checkpoint=gradient_checkpointing
    if point_weights is not None:
        from .pointcloud import FrozenUtonia,PointCloudConditioner
        model.point_conditioner=PointCloudConditioner(
            FrozenUtonia(weights=point_weights,device=device),972,
            hidden_size=backbone.config.text_config.hidden_size,token_count=128)
    return model.to(device)
