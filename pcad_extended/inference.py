"""Free generation → direct CRS execution → Native from actual committed BReps."""
import json
from pathlib import Path
import numpy as np
from cadquery2crs.representation.ir import RefKind
from .grammar import TOKEN_ID,pointer_selections
from .runtime import State, execute, key_dict, plain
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
    slots=('BODY','RESULT_BODY','PROFILE','FACE','EDGE','PLANE','AXIS','PATH','ENTITY','PROJECT_SOURCE')
    snapshot=dict(step_index=state.step_index,owners=owners,**declared,
        candidate_banks={slot:[key_dict(c) for c in state.bank(slot)] for slot in slots},
        parameter_candidates=[dict(key=key_dict(c),geometry=plain(c.geometry)) for c in state.candidates(RefKind.WORLD_DATUM)])
    (root/f'state-{state.step_index:06d}.json').write_text(json.dumps(snapshot))
    return snapshot


def rollout(model,inputs,output,max_actions=128,max_tokens=8192):
    """No target actions, slots, selections, or future states are accepted."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    state=State();model.eval()
    with (output/'events.jsonl').open('x') as events:
        for _ in range(max_actions+1):
            snapshot=write_live_snapshot(state,output/'native')
            ids,pointer_values,_=model.generate(inputs,snapshot,output/'native',max_tokens=max_tokens)
            selected=pointer_selections(ids,pointer_values)
            terminal=ids[0]==TOKEN_ID['<res>']
            if not terminal and state.step_index==max_actions: raise ValueError('generation_action_limit')
            events.write(json.dumps(dict(action_index=state.step_index,value_ids=ids,pointer_values=pointer_values))+'\n');events.flush()
            state,result=execute(ids,selected,state,terminal=terminal)
            if terminal:
                document=dict(schema_version='0.7-draft',features=state.features,sequence=state.sequence,
                    selections=state.context.selections,result_bodies=[{'body':b} for b in result])
                (output/'generated-crs.json').write_text(json.dumps(document,indent=2))
                return state,result
    raise ValueError('generation_action_limit')
