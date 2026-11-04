import copy,json,math
from pathlib import Path
from types import MethodType
import pytest
import torch
from models.crs_pointercad.token_v1 import *
from models.crs_pointercad.token_v1_model import attach,action_loss
from models.crs_pointercad.model import CRSExpandedPointerCAD
from models.crs_pointercad.contracts import ExecutionState,CandidateEntry,PointerType
from models.crs_pointercad.candidates import CandidateBank
from models.crs_pointercad.brep_bridge import FrozenCandidateKey


def test_numeric_domain_exact_integers_and_rejection():
    for v in (0,1,1023,1024,2051,2058,2**64):
        ts=uint_tokens(v);assert Reader(ts,[None]*len(ts)).uint()==v
    for role in ('length','angle','direction','scalar','knot'):assert dequantize(quantize(0,role),role)==0
    assert dequantize(quantize(1,'weight'),'weight')==1
    assert len({quantize(dequantize(i,'length'),'length') for i in range(1024)})==1024
    with pytest.raises(ValueError,match='out of range'):quantize(4.01,'length')
    with pytest.raises(ValueError):quantize(0,'positive')
    with pytest.raises(ValueError):dequantize(1024,'angle')


def test_nurbs_custom_periodic_and_nonunit_weights():
    d={'degree':2,'points':[[0,0],[.01,0],[.01,.01],[0,.01]],'knots':[0,1,2,3,4],'weights':[1,2,.5,1],'periodic':True}
    w=Writer();w.nurbs(d);r=Reader(w.tokens,w.entities);back=r.nurbs(2);validate_nurbs(back)
    assert back['periodic'] and len(back['points'])==4 and len(back['knots'])==5
    d['knots']=[0,0,0,1,2,2,2];d['periodic']=False
    w=Writer();w.nurbs(d);back=Reader(w.tokens,w.entities).nurbs(2);assert clamped(back)
    d['weights'][0]=0
    with pytest.raises(ValueError):validate_nurbs(d)


def test_loop_closure_and_wrong_model_decision_rejected():
    w=Writer();w.put('LOOP_DELTA');w.put('CounterclockwiseLoopOrientation');w.coordinate_state={}
    for pt in ([0,0],[.01,0],[.01,.01],[0,.01]):w.put('LINE_I');w.point(pt)
    w.put('LOOP_END');out,ptr=Reader(w.tokens,w.entities).decode();assert not ptr
    a=Atoms(out,3);curves=[a.curve() for _ in range(4)]
    assert all(endpoints(x)[1]==endpoints(y)[0] for x,y in zip(curves,curves[1:]+curves[:1]))
    w.tokens[2]='BIN_0'
    with pytest.raises(ValueError):Reader(w.tokens,w.entities).decode()


def tiny_fixture():
    torch.manual_seed(7)
    m=attach(CRSExpandedPointerCAD(hidden_dim=16,vocab_size=64,use_native_brep=False),make_vocabulary(['<sf>','<es>','<em>','<results_end>'])).eval()
    keys=[FrozenCandidateKey('EDGE','body_000001',i) for i in range(2)]
    bank=CandidateBank.build(PointerType.EDGE,[CandidateEntry(k,{},torch.randn(128,requires_grad=True),{}) for k in keys])
    m.candidate_view=MethodType(lambda self,*args,**kwargs:bank,m)
    ts=['<sf>','PTR_EDGE','NUM_POSITIVE','BIN_700','<es>'];v=m.value_vocabulary
    target={'action_index':0,'position':1,'kind':'EDGE','candidate_bank':0,'target_candidate':{'kind':'EDGE','owner':'body_000001','local_index':0}}
    p={'format':VERSION,'vocabulary':list(v),'value_ids':[v.index(t) for t in ts],'entity_refs':[None,target['target_candidate'],None,None,None],
       'action_boundaries':[dict(start=0,end=5,action_index=0)],'pointer_targets':[target],
       'candidate_banks':[{'snapshot_step':0,'execution_id':'test','candidates':[{'key':{'kind':'EDGE','owner':'body_000001','local_index':i}} for i in range(2)]}]}
    prefix={'input_ids':[1,2],'context_position':1};return m,prefix,p,ExecutionState(),bank


def test_two_heads_same_step_entity_and_value_feedback_are_causal():
    m,prefix,p,state,bank=tiny_fixture()
    loss,metrics,a=action_loss(m,prefix,p,0,state,None,return_details=True)
    other=copy.deepcopy(p);other['pointer_targets'][0]['target_candidate']['local_index']=1
    other['entity_refs'][1]['local_index']=1
    _,_,b=action_loss(m,prefix,other,0,state,None,return_details=True)
    # The entity selected at t=1 changes h_2 onwards, never its own query h_1.
    torch.testing.assert_close(a['hidden'][:2],b['hidden'][:2],rtol=0,atol=0)
    torch.testing.assert_close(a['pointer_logits'][0],b['pointer_logits'][0],rtol=0,atol=0)
    assert not torch.equal(a['hidden'][2:],b['hidden'][2:])
    future=copy.deepcopy(p);future['value_ids'][3]=m.value_vocabulary.index('BIN_300')
    _,_,c=action_loss(m,prefix,future,0,state,None,return_details=True)
    torch.testing.assert_close(a['hidden'][:4],c['hidden'][:4],rtol=0,atol=0)
    assert metrics['tokens']==5 and metrics['pointer_positions']==1
    loss.backward()
    assert m.value_head.weight.grad.norm()>0 and m.query_heads.queries['PTR_EDGE'].weight.grad.norm()>0
    assert m.value_embedding.weight.grad.norm()>0 and bank.entries[0].embedding.grad.norm()>0
    assert not any(x in n for n,_ in m.named_parameters() for x in ('numeric','grammar_head','degree_head','count_head','knot_head'))


def test_no_pointer_ce_for_nonpointer_token_and_null_sentinel():
    m,prefix,p,state,_=tiny_fixture();p['pointer_targets']=[];p['value_ids'][1]=m.value_vocabulary.index('BIN_0');p['entity_refs'][1]=None
    loss,metrics=action_loss(m,prefix,p,0,state,None);assert metrics['pointer_positions']==0 and float(metrics['pointer'])==0
    with pytest.raises(ValueError,match='sentinel'):decode([0],[{'kind':'EDGE'}],p['vocabulary'])


def test_unmasked_generation_pointer_is_selected_in_same_step():
    from types import SimpleNamespace
    from models.crs_pointercad.token_v1_model import generate_action
    m,prefix,p,state,bank=tiny_fixture();calls=[]
    class Head(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1));self.step=0
        def forward(self,h):
            logits=torch.full((len(m.value_vocabulary),),-100.)
            logits[m.value_vocabulary.index(['<sf>','PTR_EDGE','<es>'][self.step])]=100.;self.step+=1;return logits
    m.value_head=Head()
    def forward(self,embeddings,mask,positions,**kwargs):
        calls.append(embeddings.detach().clone())
        return SimpleNamespace(last_hidden_state=embeddings,past_key_values=None)
    m._backbone_forward=MethodType(forward,m)
    values,entities=generate_action(m,prefix,state,None,max_tokens=3)
    assert [m.value_vocabulary[i] for i in values]==['<sf>','PTR_EDGE','<es>']
    assert entities[0] is None and entities[1]['kind']=='EDGE' and entities[2] is None
    assert [x.shape[1] for x in calls]==[3,1,1] # prefix+BOS, then one position/token
    expected=m.value_embedding(torch.tensor(m.value_vocabulary.index('PTR_EDGE')))+m.feedback_for(PointerType.EDGE,bank,entities[1]['local_index'])
    torch.testing.assert_close(calls[-1][0,0],expected)
