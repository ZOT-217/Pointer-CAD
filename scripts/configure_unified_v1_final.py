"""Freeze final measured token limit and original DDP optimizer settings."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-vocab-final-20261104')
def main():
    report=json.loads((DATA/'production-report.json').read_text());train_max=report['splits']['train']['largest_input']['input_tokens'];val_max=report['splits']['val']['largest_input']['input_tokens'];limit=256*math.ceil(train_max/256)
    rows=[json.loads(l) for l in (DATA/'train/records.jsonl').read_text().splitlines()];byname={r['identity'][1]:i for i,r in enumerate(rows)}
    configs=ROOT/'configs/unified_v1';base=json.loads((configs/'production.json').read_text());base.update(compiled_train=str(DATA/'train'),max_action_tokens=limit,pointer_topology_root=str(DATA/'topology'),format=report['format'],vocabulary_size=report['vocabulary_size'],numeric_contract=report['numeric_contract'],gnn_enabled=True,pointer_no_repeat=True,pointer_remaining_set=False,pointer_random_order=False,objective='CE',validation_config=str(configs/'validation.json'))
    (configs/'production.json').write_text(json.dumps(base,indent=2)+'\n')
    smoke=dict(base);smoke.update(production=False,audit_gradients=True,budget_seconds=1800,save_every=1,max_steps=2)
    samples=[('sample-13130',0),('sample-13130',1),('sample-13130',2),('sample-29574',0),('sample-57980',4),('sample-57980',1),('sample-67702',1),('sample-67702',2),('sample-33087',13),('sample-13082',14),('sample-20350',2),('sample-20350',5),('sample-20350',7),('sample-08257',15)]
    # Include actual longest Train action, not the historical 19,308-position case.
    longest=report['splits']['train']['longest_action'];samples.append((longest['identity'][1],longest['action']));samples.append(('sample-29574',2))
    smoke['smoke_actions']=[[byname[s],ai] for s,ai in samples];assert len(smoke['smoke_actions'])==16
    (configs/'smoke.json').write_text(json.dumps(smoke,indent=2)+'\n')
    validation={'format':report['format'],'vocabulary_size':report['vocabulary_size'],'numeric_contract':report['numeric_contract'],'compiled_val':str(DATA/'val'),'model_path':base['model'],'pointer_topology_root':str(DATA/'topology'),'max_action_tokens':256*math.ceil(max(train_max,val_max)/256),'free_max_tokens':32768,'free_subset':str(configs/'validation-subset.json'),'checkpoint_interval':base['save_every'],'test_used':False}
    (configs/'validation.json').write_text(json.dumps(validation,indent=2)+'\n');print(json.dumps({'max_action_tokens':limit,'measured_train_max_input_tokens':train_max,'measured_val_max_input_tokens':val_max,'smoke_actions':smoke['smoke_actions']}))
if __name__=='__main__':main()
