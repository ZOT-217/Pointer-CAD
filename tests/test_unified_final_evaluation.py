import pytest
from scripts.evaluate_unified_v1 import selection_metrics,ratios,bank_bucket

def row(scope,i):return {'scope':[0,scope,'EDGE'],'unique':True,'entity':{'kind':'EDGE','owner':'body_1','local_index':i}}

def test_set_metrics_keep_missed_extra_lists_and_duplicates():
    g=[row('a',1),row('a',2),row('b',1)]
    p=[row('a',1),row('a',1),row('c',3)]
    m=ratios(selection_metrics(g,p))
    assert m['precision']==.5 and m['recall']==pytest.approx(1/3)
    assert m['duplicate_rate']==pytest.approx(1/3) and m['exact_set_accuracy']==0
    assert m['lists']==3 and m['predicted_cardinality']==3 and m['gt_cardinality']==3

def test_partial_generation_never_counts_as_exact():
    g=[row('a',1)]
    assert ratios(selection_metrics(g,g,False))['exact_set_accuracy']==0
    assert ratios(selection_metrics(g,g,True))['exact_set_accuracy']==1

def test_metric_weighting_and_bank_boundaries():
    m=ratios({'tokens':10,'value_loss_sum':20.,'value_correct':7,'pointers':2,'hit5_count':1})
    assert m['value_ce']==2 and m['value_accuracy']==.7 and m['hit5']==.5
    assert [bank_bucket(x) for x in (100,101,1000,1001,10000,20445)]==['<=100','101-1000','101-1000','1001-10000','1001-10000','>10000']

def test_generation_trace_and_fixed_label_mode_share_prediction_history():
    from tests.test_token_v1_selection import scripted_generation
    from models.crs_pointercad.token_v1_model import generate_action
    labels=['<sf>','PTR_EDGE','PTR_EDGE','<es>']
    m,prefix,state,bank,calls=scripted_generation(labels)
    trace=[];values,entities=generate_action(m,prefix,state,None,max_tokens=8,trace=trace)
    assert len(values)==4 and trace[2]['top10'][0]['local_index']==1
    # Deliberately contradictory Value head; fixed-label mode bypasses it only
    # for the explicitly labeled predicted-Pointer-prefix diagnostic.
    m,prefix,state,bank,calls=scripted_generation(['<es>'])
    trace=[]
    fixed=[m.value_vocabulary.index(x) for x in labels]
    v,e=generate_action(m,prefix,state,None,max_tokens=8,trace=trace,forced_values=fixed)
    assert v==fixed and [x['local_index'] for x in e if x]==[0,1]
    assert m.value_head.step==0
    # Free mode sees no forced stream/count and honors its own first terminator.
    v,e=generate_action(m,prefix,state,None,max_tokens=8)
    assert len(v)==1

def test_legacy_checkpoint_rejected_before_backbone_load():
    import torch
    from models.crs_pointercad.token_v1_model import load_checkpoint
    from models.crs_pointercad.token_v1 import VERSION
    with pytest.raises(ValueError,match='architecture-incompatible'):
        load_checkpoint({'format':'unified-cad-10bit-v1'},torch.device('cpu'))
    with pytest.raises(ValueError,match='selection contract'):
        load_checkpoint({'format':VERSION,'metadata':{}},torch.device('cpu'))

def test_old_compiled_stream_rejected_before_native_or_images(tmp_path):
    import gzip,json
    from models.crs_pointercad.token_v1_data import CompiledActions
    (tmp_path/'records.jsonl').write_text(json.dumps({'status':'compiled','actions':1,'record_key':'r','path':'old.json.gz'})+'\n')
    with gzip.open(tmp_path/'old.json.gz','wt') as f:json.dump({'format':'unified-cad-10bit-v1','record_key':'r'},f)
    data=CompiledActions(tmp_path,None,None,tmp_path/'cache',1024)
    with pytest.raises(ValueError,match='supervision identity'):
        data.item(0,0)
    data.close()
