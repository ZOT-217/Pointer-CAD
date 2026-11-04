"""Verify all canonical memberships and measured lengths; freeze Val-only subset."""
import argparse,collections,gzip,hashlib,json,math
from pathlib import Path
from models.crs_pointercad.token_v1 import VERSION
from models.crs_pointercad.token_v1_selection import ACTION_TOKENS
EXPECTED={'train':(41285,500018),'val':(768,13811),'test':(1536,27050)}

def summarize(root):
    report={'format':VERSION,'splits':{},'truncation':False,'source':'original certified B+; Sketch-v2.2 used only for immutable RGB prefix'}
    for split,expected in EXPECTED.items():
        directory=root/split;complete=json.loads((directory/'complete.json').read_text());rows=[json.loads(l) for l in (directory/'records.jsonl').read_text().splitlines()];source=[json.loads(l) for l in open(f'/mnt/aoss/mixed500k-v3/indexes/{split}_records.jsonl')]
        assert complete['format']==VERSION and complete['failed']==0 and complete['mode']=='production'
        assert (len(rows),sum(r['actions'] for r in rows))==expected
        assert [r['record_key'] for r in rows]==[r['record_key'] for r in source]
        assert len({r['path'] for r in rows})==len(rows)
        sources=collections.Counter();ops=collections.Counter();lengths=[];longest=None;maxinput=None;bytes_=0
        for r,s in zip(rows,source):
            assert r['identity']==s['identity'] and r['actions']==s['action_count'] and r['split']==s['split'] and r['source']==s['source'] and r['operation_histogram']==s['operation_histogram']
            assert len(r['action_tokens'])==r['actions'] and sum(r['action_tokens'])==r['tokens'] and r['status']=='compiled'
            assert sum(r['operation_histogram'].values())==r['actions']
            bytes_+=(directory/r['path']).stat().st_size;sources[r['source']]+=r['actions'];ops.update(r['operation_histogram'])
            for ai,n in enumerate(r['action_tokens']):
                entry={'identity':r['identity'],'record_key':r['record_key'],'action':ai,'action_tokens':n,'conditioning_tokens':r['conditioning_tokens'],'input_tokens':n+r['conditioning_tokens']}
                if longest is None or n>longest['action_tokens']:longest=entry
                if maxinput is None or entry['input_tokens']>maxinput['input_tokens']:maxinput=entry
                lengths.append(n)
        lengths.sort();percentiles={str(p):lengths[min(len(lengths)-1,math.ceil(p*len(lengths))-1)] for p in (.5,.9,.95,.99,1.)}
        report['splits'][split]={'records':len(rows),'actions':len(lengths),'tokens':sum(lengths),'source_actions':dict(sources),'operation_actions':dict(ops),'action_length_percentiles':percentiles,'longest_action':longest,'largest_input':maxinput,'compressed_bytes':bytes_,'ordered_membership_preserved':True,'records_sha256':hashlib.sha256((directory/'records.jsonl').read_bytes()).hexdigest()}
    report['max_input_tokens']=max(s['largest_input']['input_tokens'] for s in report['splits'].values());return report

def freeze_val(root,destination,count=36):
    actions=[]
    for ri,line in enumerate((root/'val/records.jsonl').read_text().splitlines()):
        row=json.loads(line)
        with gzip.open(root/'val'/row['path'],'rt') as f:p=json.load(f)['supervision']
        targets=collections.defaultdict(list)
        for t in p['pointer_targets']:targets[t['action_index']].append(t)
        for ai,b in enumerate(p['action_boundaries']):
            labels=[p['vocabulary'][v] for v in p['value_ids'][b['start']:b['end']]];op=next((x for x in labels if x in ACTION_TOKENS),'unknown');ts=targets[ai];nb=max([len(p['candidate_banks'][t['candidate_bank']]['candidates']) for t in ts]+[0]);multi=sum(t['kind']=='EDGE' for t in ts)>1;paired='TwoDistancesChamferType' in labels
            tags={'source/'+row['source'],'operation/'+op,'bank/'+('large' if nb>1000 else 'small')}
            if multi:tags.add('multi_EDGE')
            if paired:tags.add('TwoDistances')
            actions.append({'record_key':row['record_key'],'record_index':ri,'identity':row['identity'],'action':ai,'source':row['source'],'operation':op,'max_bank':nb,'multi_edge':multi,'paired':paired,'tags':sorted(tags),'tokens':b['end']-b['start']})
    # Cover all represented sources, operations, bank sizes and selection types,
    # then fill deterministically without consulting losses or Test records.
    chosen=[];uncovered=set(t for a in actions for t in a['tags']);remaining=sorted(actions,key=lambda a:hashlib.sha256((a['record_key']+str(a['action'])).encode()).hexdigest())
    while uncovered and len(chosen)<count:
        best=max(remaining,key=lambda a:(len(set(a['tags'])&uncovered),a['max_bank']))
        chosen.append(best);remaining.remove(best);uncovered-=set(best['tags'])
    largest=max(remaining,key=lambda a:a['max_bank'])
    if largest not in chosen:chosen.append(largest);remaining.remove(largest)
    chosen.extend(remaining[:count-len(chosen)])
    result={'split':'validation','format':VERSION,'selection':'fixed metadata coverage then SHA256 order; no model scores or Test','actions':chosen,'coverage':sorted(set(t for a in chosen for t in a['tags'])),'uncovered':sorted(uncovered),'all_val_max_bank':max(a['max_bank'] for a in actions)}
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--subset',type=Path,required=True);a=p.parse_args()
    report=summarize(a.root);subset=freeze_val(a.root,a.subset);report['free_val_actions']=len(subset['actions']);a.report.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
