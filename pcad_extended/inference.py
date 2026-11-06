"""Free generation → direct CRS execution → Native from actual committed BReps."""
import json
from pathlib import Path
import numpy as np
from cadquery2crs.representation.ir import RefKind
from .grammar import TOKEN_ID,pointer_selections,BANK_KINDS
from .runtime import State, execute, key_dict, plain,candidate_snapshot
from .native import sample_owner, declared_arrays


def write_live_snapshot(state, root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);owners=[]
    for body,shape in state.context.bodies.items():
        block='live-'+body
        if not (root/f'{block}.json').exists():
            # Executed coordinates already have the model's global units.
            sample_owner(shape,body,{'center':[0.,0.,0.],'scale':1.},root/block)
        owners.append(dict(owner=body,block=block))
    profiles={pid:dict(geometry=p,transform=t) for pid,(p,t) in state.context.profiles.items()}
    arrays,declared=declared_arrays(profiles,state.context.references)
    np.savez_compressed(root/f'declared-{state.step_index:06d}.npz',**arrays)
    banks,parameters=candidate_snapshot(state)
    snapshot=dict(step_index=state.step_index,global_transform=state.global_transform,owners=owners,**declared,
        candidate_banks=banks,
        parameter_candidates=parameters)
    (root/f'state-{state.step_index:06d}.json').write_text(json.dumps(snapshot))
    return snapshot


def rollout(model,inputs,output,*,global_transform,max_actions=128,max_tokens=8192):
    """No target actions, slots, selections, or future states are accepted."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    state=State(global_transform=global_transform);model.eval()
    (output/'normalization.json').write_text(json.dumps({'global':global_transform},indent=2))
    with (output/'events.jsonl').open('x') as events:
        for _ in range(max_actions+1):
            snapshot=write_live_snapshot(state,output/'native')
            ids,pointer_values,_=model.generate(inputs,snapshot,output/'native',max_tokens=max_tokens)
            selected=pointer_selections(ids,pointer_values)
            terminal=ids[0]==TOKEN_ID['<em>']
            if not terminal and state.step_index==max_actions: raise ValueError('generation_action_limit')
            events.write(json.dumps(dict(action_index=state.step_index,value_ids=ids,pointer_values=pointer_values))+'\n');events.flush()
            state,result=execute(ids,selected,state,terminal=terminal)
            if terminal:
                document=dict(schema_version='0.7-draft',features=state.features,sequence=state.sequence,
                    selections=state.context.selections,result_bodies=[{'body':b} for b in result])
                (output/'generated-crs.json').write_text(json.dumps(document,indent=2))
                return state,result
    raise ValueError('generation_action_limit')
