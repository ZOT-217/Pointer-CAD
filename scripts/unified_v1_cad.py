"""Deterministic completed-action parser/executor; no model routing or GT repair."""
import os,sys
from pathlib import Path
sys.path.insert(0,os.environ.get('POINTER_V06_B3_SOURCE','/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021')+'/src')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models/crs_pointercad'))
from token_v1 import decode
from cadquery2crs.representation.parser_v03 import parse_program_v03,PointerTokenStreamV03
from cadquery2crs.representation.bindings_v02 import CausalBindingsV02,PointerBindingV02,BoundCandidateV02,CausalBankV02
from cadquery2crs.representation.ir import RefKind,SelectionTarget
from cadquery2crs.runtime import CandidateKey
from pointer_v06_cad_worker import lower_action_v03,execute_action_v03,_target_for_candidate,KINDS


def parse_certified_probe(payload,original):
    """Validation only: use certified prefix banks, not source numeric decisions."""
    from cadquery2crs.supervision.serialization_v06 import deserialize_supervision_v06
    from cadquery2crs.supervision.validation_v06 import sample_bindings_v06
    sample=deserialize_supervision_v06(original);old=sample_bindings_v06(sample)
    atoms,rows=decode(payload['value_ids'],payload['entity_refs'],payload['vocabulary'])
    targets={t['position']:t for t in payload['pointer_targets']};pointers=[]
    for r in rows:
        t=targets[r['token_position']];k=r['key']
        pointers.append(PointerBindingV02(old.execution_id,t['snapshot_step'],t['action_index'],r['position'],RefKind(k['kind']),CandidateKey(RefKind(k['kind']),k['owner'],k['local_index']),t['target_index']))
    return parse_program_v03(PointerTokenStreamV03(tuple(atoms)),bindings=CausalBindingsV02(old.execution_id,old.banks,tuple(pointers)))


def execute_completed(value_ids,entities,vocabulary,state,*,final=False):
    """Only generated values + selected keys + actual committed prefix are inputs."""
    atoms,rows=decode(value_ids,entities,vocabulary,reference_count=len(state.context.references))
    if not atoms or atoms[-1]!=('<em>' if final else '<es>'):raise ValueError('completed action terminator missing')
    if not final:atoms=atoms+['<em>']  # parser envelope; action terminator was already predicted
    step=state.step_index;eid='unified-v1-live';banks=[];actual={};selected={}
    by_feature={r['feature']:i for i,r in enumerate(state.sequence)}
    owners={pid:by_feature[fid] for fid,f in state.features.items() if f['type']=='Sketch' for pid in f['profiles']}
    owners.update({rid:by_feature[fid] for fid,f in state.features.items() if f['type']=='Sketch' for rid in f['references']})
    for kind in KINDS:
        candidates=state.candidates(kind,include_historical=kind in (RefKind.BODY,RefKind.EDGE,RefKind.FACE));bound=[]
        for candidate in candidates:
            key=candidate.key;actual[key]=candidate
            created=by_feature[state.body_graph[key.owner][0]] if kind in (RefKind.BODY,RefKind.EDGE,RefKind.FACE) else owners.get(key.owner,max(0,step-1))
            bound.append(BoundCandidateV02(key,_target_for_candidate(candidate),created))
        banks.append(CausalBankV02(eid,step,kind,tuple(bound)))
    pointers=[]
    for row in rows:
        key=row['key'];kind=RefKind(key['kind']);key=CandidateKey(kind,key['owner'],key['local_index']);bank=next(b for b in banks if b.kind==kind)
        matches=[i for i,c in enumerate(bank.candidates) if c.key==key]
        if len(matches)!=1:raise ValueError('generated pointer absent from live prefix')
        index=matches[0];target=bank.candidates[index].target
        if isinstance(target,SelectionTarget):selected[target.selection_id]=actual[key]
        pointers.append(PointerBindingV02(eid,step,step,row['position'],kind,key,index))
    counts={op:sum(f['type']==op for f in state.features.values()) for op in {f['type'] for f in state.features.values()}}
    program=parse_program_v03(PointerTokenStreamV03(tuple(atoms)),bindings=CausalBindingsV02(eid,tuple(banks),tuple(pointers)),action_offset=step,
                             profile_count=len(state.context.profiles),reference_count=len(state.context.references),feature_counts=counts,require_results=final)
    if len(program.actions)!=1:raise ValueError('expected exactly one completed action')
    feature,selections=lower_action_v03(program.actions[0],state,selected)
    if feature['type']=='SplitFeature':feature['split_plane']['type']='Plane3D'
    committed=execute_action_v03(program.actions[0],feature,selections,state)
    if final:
        from cadquery2crs.crs.validation import document_v07_from_dict
        document_v07_from_dict({'schema_version':'0.7-draft','features':committed.features,'sequence':list(committed.sequence),
                               'selections':committed.context.selections,'result_bodies':[{'body':b} for b in program.result_bodies]})
    return committed,program.result_bodies
