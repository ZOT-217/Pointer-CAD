import copy
from types import MethodType, SimpleNamespace

import pytest
import torch

from models.crs_pointercad.brep_bridge import FrozenCandidateKey as Key
from models.crs_pointercad.candidates import CandidateBank
from models.crs_pointercad.contracts import CandidateEntry, PointerType
from models.crs_pointercad.token_v1_selection import TokenSelection, TopologyUnavailable, receipt_resolver
from models.crs_pointercad.token_v1_model import action_loss, attach, generate_action
from tests.test_token_v1 import tiny_fixture


def bank(kind, n, owner="body_000001"):
    return CandidateBank.build(PointerType("PTR_"+kind), [
        CandidateEntry(Key(kind, owner, i), {}, torch.randn(128), {}) for i in range(n)])


def start(*labels, brep=None):
    s = TokenSelection(7, brep)
    for label in labels:
        s.observe_label(label)
    return s


def test_key_identity_permutation_and_action_list_boundaries():
    b = bank("EDGE", 3)
    s = start("<sf>")
    s.observe_pointer("PTR_EDGE", b, 1)
    permuted = b.permute_storage([2, 0, 1])
    assert s.valid_mask(permuted, s.role("PTR_EDGE")).tolist() == [True, True, False]
    s.observe_label("<lv>")  # actual list boundary, before the action ends
    assert s.valid_mask(b, s.role("PTR_EDGE")).all()
    s.observe_label("<es>")
    s.observe_label("<sf>")
    assert s.valid_mask(b, s.role("PTR_EDGE")).all()
    bodies = bank("BODY", 2)
    s = start("<sbool>", "<bo>", "CUT")
    s.observe_pointer("PTR_BODY", bodies, 0)
    assert s.valid_mask(bodies, s.role("PTR_BODY")).tolist() == [False, True]
    s.observe_label("<list_sep>")
    assert s.valid_mask(bodies, s.role("PTR_BODY")).all()
    s.observe_pointer("PTR_BODY", bodies, 0)


def test_single_ordered_and_equal_distance_are_not_pairs():
    for op in ("<sw>", "<sr>", "<ssplit>"):
        s = start(op); b = bank("EDGE", 2)
        s.observe_pointer("PTR_EDGE", b, 0)
        assert s.valid_mask(b, s.role("PTR_EDGE")).all()
    s = start("<sc>", "EqualDistanceChamferType"); b = bank("EDGE", 2)
    s.observe_pointer("PTR_EDGE", b, 0)
    assert s.valid_mask(b, s.role("PTR_EDGE")).tolist() == [False, True]
    s.observe_label("<lv>")  # no FACE required by EqualDistance


def test_pairs_share_faces_use_exact_keys_and_never_broaden():
    eb, fb = bank("EDGE", 3), bank("FACE", 3)
    e = [x.external_key for x in eb]; f = [x.external_key for x in fb]
    brep = SimpleNamespace(edge_keys=e[:2], face_keys=f, face_adjacency=[(0, 1), (0, 2)], loose_edge_keys=e[2:])
    s = start("<sc>", "TwoDistancesChamferType", brep=brep)
    for i, expected in ((0, [True, True, False]), (1, [True, False, True])):
        s.observe_pointer("PTR_EDGE", eb, i)
        assert s.valid_mask(fb, s.role("PTR_FACE")).tolist() == expected
        s.observe_pointer("PTR_FACE", fb, 0)  # legitimate shared FACE
    assert s.valid_mask(eb, s.role("PTR_EDGE")).tolist() == [False, False, True]
    s.observe_pointer("PTR_EDGE", eb, 2)
    with pytest.raises(TopologyUnavailable, match="no certified FACE adjacency"):
        s.valid_mask(fb, s.role("PTR_FACE"))
    with pytest.raises(ValueError, match="before.*FACE"):
        s.observe_label("<es>")
    wrong_owner = bank("FACE", 3, "body_000002")
    s = start("<sc>", "TwoDistancesChamferType", brep=brep)
    s.observe_pointer("PTR_EDGE", eb, 0)
    with pytest.raises(TopologyUnavailable, match="absent from bank"):
        s.valid_mask(wrong_owner, s.role("PTR_FACE"))
    partial = CandidateBank.build(PointerType.FACE, [fb.entries[0]])
    with pytest.raises(TopologyUnavailable, match="absent from bank"):
        s.valid_mask(partial, s.role("PTR_FACE"))
    with pytest.raises(ValueError, match="illegal prefix"):
        s.observe_pointer("PTR_FACE", fb, 2)


def test_exact_prefix_resolver_only_sees_selected_edge_and_rejects_stale_receipt():
    eb,fb=bank('EDGE',1),bank('FACE',3); calls=[]
    def resolve(edge):
        calls.append(edge)
        return [fb.index_to_external(0),fb.index_to_external(2)]
    s=TokenSelection(7,topology_resolver=resolve)
    s.observe_label('<sc>');s.observe_label('TwoDistancesChamferType')
    s.observe_pointer('PTR_EDGE',eb,0)
    assert calls==[]
    assert s.valid_mask(fb,s.role('PTR_FACE')).tolist()==[True,False,True]
    s.observe_pointer('PTR_FACE',fb,2)
    assert calls==[eb.index_to_external(0)]  # cached, no teacher FACE passed
    receipt=dict(format='unified-pointer-exact-incidence-v1',action_index=7,execution_id='e',entries=[])
    with pytest.raises(ValueError,match='certified prefix'):
        receipt_resolver(receipt,SimpleNamespace(action_index=8,certified_execution_id='e'))
    with pytest.raises(ValueError,match='certified prefix'):
        receipt_resolver(receipt,SimpleNamespace(action_index=7,certified_execution_id='other'))


def test_paired_teacher_and_predicted_masks_and_feedback_match():
    from models.crs_pointercad.token_v1 import make_vocabulary,VERSION
    from models.crs_pointercad.model import CRSExpandedPointerCAD
    from models.crs_pointercad.contracts import ExecutionState
    labels=['<sc>','TwoDistancesChamferType','PTR_EDGE','PTR_FACE','PTR_EDGE','PTR_FACE','<es>']
    v=make_vocabulary(['<sc>','TwoDistancesChamferType','<es>','<em>','<results_end>'])
    m=attach(CRSExpandedPointerCAD(hidden_dim=16,vocab_size=64,use_native_brep=False),v).eval()
    eb,fb=bank('EDGE',2),bank('FACE',3);banks={PointerType.EDGE:eb,PointerType.FACE:fb}
    m.candidate_view=MethodType(lambda self,state,kind,**kw:banks[kind],m)
    m._native_maps=MethodType(lambda self,*a,**kw:[({},{},{},{})],m)
    brep=SimpleNamespace(edge_keys=tuple(e.external_key for e in eb),face_keys=tuple(e.external_key for e in fb),face_adjacency=[(0,1),(0,2)],loose_edge_keys=())
    keys=lambda b:[dict(kind=e.external_key.kind,owner=e.external_key.owner,local_index=e.external_key.local_index) for e in b]
    ets,fts=keys(eb),keys(fb);refs=[None,None,ets[0],fts[0],ets[1],fts[0],None]
    targets=[dict(position=i,action_index=0,kind=refs[i]['kind'],candidate_bank=0 if refs[i]['kind']=='EDGE' else 1,target_candidate=refs[i]) for i in (2,3,4,5)]
    p=dict(format=VERSION,vocabulary=v,value_ids=[v.index(l) for l in labels],entity_refs=refs,pointer_targets=targets,
           action_boundaries=[dict(start=0,end=len(labels))],candidate_banks=[dict(snapshot_step=0,candidates=[dict(key=k) for k in ks]) for ks in (ets,fts)])
    prefix=dict(input_ids=[1,2],context_position=1);state=ExecutionState()
    _,_,detail=action_loss(m,prefix,p,0,state,brep,return_details=True)
    assert [x.tolist() for x in detail['valid_masks']]==[[True,True],[True,True,False],[False,True],[True,False,True]]
    class Head(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1));self.i=0
        def forward(self,h):
            out=torch.full((len(v),),-100.);out[v.index(labels[self.i])]=100.;self.i+=1;return out
    m.value_head=Head();calls=[]
    m.query_heads.score=lambda hidden,b,kind: -torch.arange(len(b),dtype=torch.float)
    def forward(self,embeddings,mask,positions,**kw):
        calls.append(embeddings.detach().clone());return SimpleNamespace(last_hidden_state=embeddings,past_key_values=None)
    m._backbone_forward=MethodType(forward,m)
    _,entities=generate_action(m,prefix,state,brep,max_tokens=7)
    assert entities==refs
    # Both selected FACE feedback inputs equal their training equivalents.
    for pos in (4,6):torch.testing.assert_close(calls[pos][0,0],detail['inputs'][0,pos])


def two_pointer_fixture():
    m, prefix, p, state, b = tiny_fixture()
    p["value_ids"][2] = m.value_vocabulary.index("PTR_EDGE")
    t = copy.deepcopy(p["pointer_targets"][0]); t["position"] = 2
    t["target_candidate"]["local_index"] = 1
    p["pointer_targets"].append(t); p["entity_refs"][2] = t["target_candidate"]
    return m, prefix, p, state, b


def test_teacher_masks_previous_gt_only_and_does_not_force_stop():
    m, prefix, p, state, b = two_pointer_fixture()
    loss, _, details = action_loss(m, prefix, p, 0, state, None, return_details=True)
    assert details["valid_masks"][0].tolist() == [True, True]
    assert details["valid_masks"][1].tolist() == [False, True]
    reordered=copy.deepcopy(p);reordered['pointer_targets'].reverse()
    _,_,again=action_loss(m,prefix,reordered,0,state,None,return_details=True)
    assert all(torch.equal(a,b) for a,b in zip(details['pointer_logits'],again['pointer_logits']))
    assert torch.isfinite(loss)
    assert details["inputs"].shape[1] == len(p["value_ids"])
    loss.backward()
    assert m.query_heads.queries["PTR_EDGE"].weight.grad is not None
    invalid = copy.deepcopy(p); invalid["entity_refs"][2]["local_index"] = 0
    with pytest.raises(ValueError, match="illegal prefix"):
        action_loss(m, prefix, invalid, 0, state, None)


def scripted_generation(labels):
    m, prefix, p, state, b = tiny_fixture(); calls = []
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.zeros(1)); self.step = 0
        def forward(self, hidden):
            scores = torch.full((len(m.value_vocabulary),), -100.)
            scores[m.value_vocabulary.index(labels[self.step])] = 100.
            self.step += 1
            return scores
    m.value_head = Head()
    m.query_heads.score = lambda *a, **kw: torch.tensor([10., 0.])
    def forward(self, embeddings, mask, positions, **kwargs):
        calls.append(embeddings.detach().clone())
        return SimpleNamespace(last_hidden_state=embeddings, past_key_values=None)
    m._backbone_forward = MethodType(forward, m)
    return m, prefix, state, b, calls


def test_generation_uses_predictions_and_model_termination_even_at_exhaustion():
    labels = ["<sf>", "PTR_EDGE", "PTR_EDGE", "<es>"]
    m, prefix, state, b, calls = scripted_generation(labels)
    values, entities = generate_action(m, prefix, state, None, max_tokens=4)
    assert [m.value_vocabulary[i] for i in values] == labels
    assert [e["local_index"] for e in entities if e] == [0, 1]
    expected = m.value_embedding(torch.tensor(m.value_vocabulary.index("PTR_EDGE"))) + m.feedback_for(PointerType.EDGE, b, 1)
    torch.testing.assert_close(calls[-1][0, 0], expected)
    m, prefix, state, _, _ = scripted_generation(["<sf>"]+["PTR_EDGE"]*3)
    with pytest.raises(ValueError, match="exhausted"):
        generate_action(m, prefix, state, None, max_tokens=4)


def test_real_native_gnn_scores_and_feedback_keep_owner_and_receive_gradients():
    from tests.test_pointer_v06_consumer import SMOKE_SELECTION
    from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus, load_v06_selection
    from models.crs_pointercad.model import CRSExpandedPointerCAD
    from models.crs_pointercad.token_v1 import make_vocabulary
    corpus = CertifiedPointerV06Corpus(load_v06_selection(SMOKE_SELECTION), split="train")
    try:
        key = tuple(corpus.manifest["records"][1]["identity"])
        state, brep = corpus.state_for(key, 2)
        m = attach(CRSExpandedPointerCAD(hidden_dim=16, use_native_brep=True, edge_owner_context=True), make_vocabulary([])).eval()
        with torch.no_grad():
            m.edge_owner_context.projection.weight.fill_(.01)
        maps = m._native_maps((state,), [brep])[0]
        b = m.candidate_view(state, PointerType.EDGE, native_maps=maps)
        i = next(i for i,e in enumerate(b) if e.external_key in maps[3])
        entry = b.entries[i]
        feedback = m.feedback_for(PointerType.EDGE, b, i)
        torch.testing.assert_close(feedback, m.feedback(PointerType.EDGE, entry.embedding))
        assert not torch.equal(entry.embedding, entry.legal_metadata["selection_graph_feedback"])
        faces=m.candidate_view(state,PointerType.FACE,native_maps=maps)
        face=next(e for e in faces if e.external_key in maps[3])
        torch.testing.assert_close(face.embedding,face.legal_metadata['selection_base_feedback']+.1*maps[3][face.external_key])
        fi=faces.external_to_index(face.external_key)
        torch.testing.assert_close(m.feedback_for(PointerType.FACE,faces,fi),m.feedback(PointerType.FACE,face.embedding))
        score = m.query_heads.score(torch.randn(16), b, PointerType.EDGE)
        score.square().sum().backward(retain_graph=True)
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.brep.graph_encoder.parameters())
        m.zero_grad(set_to_none=True)
        feedback.square().sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.brep.graph_encoder.parameters())
        assert m.edge_owner_context.projection.weight.grad.norm()>0
    finally:
        corpus.close()
