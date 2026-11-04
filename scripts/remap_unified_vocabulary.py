"""One compiled-only pass: verify contracts, count tokens, remap IDs into a tar.

No CRS/Native/RGB reads. The source archive and all active deployments are read-only.
Complete markers are written only after all members and expected splits pass.
"""
import argparse,collections,gzip,io,json,tarfile,time
from pathlib import Path
from models.crs_pointercad.token_v1 import VERSION,NUMERIC_CONTRACT,REMOVED_TOKENS,make_vocabulary
from models.crs_pointercad.token_v1_selection import ACTION_TOKENS
EXPECTED={'train':(41285,500018),'val':(768,13811),'test':(1536,27050)}

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);a.report.mkdir(parents=True,exist_ok=True)
    archive=a.output/'packages/supervision.tar';archive.parent.mkdir();partial=archive.with_suffix('.partial')
    stats={s:dict(records=0,actions=0,tokens=0,pointers=0,max_action_tokens=0,max_record_tokens=0,max_bank=0,token_frequency=collections.Counter(),source_actions=collections.Counter(),operation_actions=collections.Counter(),text=collections.Counter()) for s in EXPECTED}
    locations={};metadata={};fixtures={};covered=set();oldv=newv=mapping=None;began=time.monotonic()
    with tarfile.open(a.input,'r|') as source,tarfile.open(partial,'w',format=tarfile.USTAR_FORMAT) as dest:
        for member in source:
            if not member.isfile():continue
            name=member.name;raw=source.extractfile(member).read()
            if not name.endswith('.json.gz'):
                metadata[name]=raw;continue
            p=json.loads(gzip.decompress(raw));s=p['supervision'];split=name.split('/')[0];st=stats[split]
            if oldv is None:
                oldv=s['vocabulary'];assert len(oldv)==1190
                newv=make_vocabulary(oldv[:121]);assert newv==[v for v in oldv if v not in REMOVED_TOKENS]
                mapping={i:newv.index(v) for i,v in enumerate(oldv) if v not in REMOVED_TOKENS}
                dump(a.report/'vocabulary-before.json',oldv);dump(a.report/'vocabulary-final.json',newv);dump(a.report/'old-to-new-id.json',mapping)
            assert p['format']==s['format']==NUMERIC_CONTRACT and s['vocabulary']==oldv,(name,'format/vocab')
            assert set(s)=={'format','vocabulary','value_ids','entity_refs','pointer_targets','candidate_banks','action_boundaries','implicit_loops','explicit_loop_fallbacks','quantization'},(name,'unexpected auxiliary ID field')
            ids=s['value_ids'];refs=s['entity_refs'];bounds=s['action_boundaries'];targets=s['pointer_targets'];banks=s['candidate_banks']
            assert len(ids)==len(refs) and all(type(i) is int and i in mapping for i in ids),(name,'unknown/removed token')
            labels=[oldv[i] for i in ids];st['token_frequency'].update(labels)
            assert bounds[0]['start']==0 and bounds[-1]['end']==len(ids)
            assert all(x['end']==y['start'] for x,y in zip(bounds,bounds[1:]))
            active={i for i,t in enumerate(labels) if t.startswith('PTR_')}
            assert len(targets)==len(active) and {t['position'] for t in targets}==active
            assert all((r is not None)==(i in active) for i,r in enumerate(refs))
            for t in targets:
                ai=t['action_index'];b=bounds[ai];pos=t['position'];bank=banks[t['candidate_bank']];candidate=bank['candidates'][t['target_index']]
                assert b['start']<=pos<b['end'] and b['action_index']==ai
                assert labels[pos]=='PTR_'+t['kind'] and refs[pos]==t['target_candidate']==candidate['key']
                assert t['span']=={'start':pos,'end':pos+1}
                assert bank['snapshot_step']==ai==t['snapshot_step'] and bank['execution_id']==t['execution_id']
                assert all(c['creation_action_index']<ai for c in bank['candidates'])
            assert labels[-1]=='<em>'
            tags={'source/'+p['source']};opcount=collections.Counter()
            for ai,b in enumerate(bounds):
                ts=labels[b['start']:b['end']];assert b['action_index']==ai
                assert ts[0] in ACTION_TOKENS and ts[-1] in ('<es>','<em>')
                assert '<es>' in ts
                op=ACTION_TOKENS[ts[0]] if isinstance(ACTION_TOKENS,dict) else ts[0]
                opcount[op]+=1;tags.add('operation/'+ts[0])
                st['max_action_tokens']=max(st['max_action_tokens'],len(ts))
            for token in ('KNOT_UNIT_GAPS','WEIGHTS','NURBS_DELTA_2','NURBS_DELTA_3','NURBS_I','ARC_BULGE_I','TwoDistancesChamferType'):
                if token in labels:tags.add(token)
            if labels.count('LOOP_DELTA')>1:tags.add('multi_loop')
            maxbank=max([len(b['candidates']) for b in banks]+[0]);st['max_bank']=max(st['max_bank'],maxbank)
            if maxbank>=20000:tags.add('bank_20k')
            if 'sample-54578' in p['identity']:tags.add('longest_action')
            if 'sample-29574' in p['identity']:tags.add('large_2051_nurbs')
            if 'sample-67380' in p['identity']:tags.add('bank_20445')
            if 'sample-08257' in p['identity']:tags.add('exact_topology_receipt')
            # Text stays UTF8 byte encoding. Count actual values by operation/source;
            # source-field descriptors are inspected only for representatives later.
            for i,t in enumerate(labels):
                if t=='TEXT':
                    end=labels.index('TEXT_END',i+1);value=bytes(int(x[4:]) for x in labels[i+1:end]).decode()
                    b=next(b for b in bounds if b['start']<=i<b['end'])
                    st['text'][json.dumps([p['source'],labels[b['start']],value],ensure_ascii=False)]+=1
                    tags.add('TEXT/'+p['source'])
            st['records']+=1;st['actions']+=len(bounds);st['tokens']+=len(ids);st['pointers']+=len(targets);st['max_record_tokens']=max(st['max_record_tokens'],len(ids))
            st['source_actions'][p['source']]+=len(bounds);st['operation_actions'].update(p['operation_histogram'])
            # These are the ONLY three changed fields. All positions, keys, bank
            # order, asset references, backbone IDs and numeric metadata stay intact.
            s['value_ids']=[mapping[i] for i in ids];s['vocabulary']=newv;s['format']=VERSION;p['format']=VERSION
            assert [newv[i] for i in s['value_ids']]==labels
            out=gzip.compress(json.dumps(p,separators=(',',':'),ensure_ascii=False).encode(),compresslevel=1,mtime=0)
            if tags-covered:
                selected=sorted(tags-covered);covered.update(tags);fixtures[name]={'tags':selected,'identity':p['identity']}
                path=a.report/'fixtures'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out)
            ti=tarfile.TarInfo(name);ti.size=len(out);ti.mtime=0
            offset=dest.offset+512;dest.addfile(ti,io.BytesIO(out))
            locations[name]={'archive':str(archive),'offset':offset,'size':len(out)}
            if sum(x['records'] for x in stats.values())%2000==0:print(json.dumps({'records':sum(x['records'] for x in stats.values()),'seconds':round(time.monotonic()-began,1)}),flush=True)
    for split,(nr,na) in EXPECTED.items():
        st=stats[split];assert (st['records'],st['actions'])==(nr,na)
        rows=[json.loads(l) for l in metadata[split+'/records.jsonl'].splitlines()]
        assert len(rows)==nr and sum(r['actions'] for r in rows)==na
        assert sum(r['tokens'] for r in rows)==st['tokens']
        assert max(max(r['action_tokens']) for r in rows)==st['max_action_tokens']
        assert {split+'/'+r['path'] for r in rows}=={n for n in locations if n.startswith(split+'/')}
        st.update(vocabulary_size=len(newv),format=VERSION,numeric_contract=NUMERIC_CONTRACT,unknown_tokens=0,obsolete_tokens=0,pointer_mapping_failures=0,unsupported_actions=0,max_input_tokens=max(max(r['action_tokens'])+r['conditioning_tokens'] for r in rows))
    partial.rename(archive)
    # Index bytes and split membership remain exact. Markers are published last.
    markers={}
    for name,raw in metadata.items():
        path=a.output/name;path.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith('complete.json'):
            value=json.loads(raw);value.update(format=VERSION,vocabulary_size=len(newv),numeric_contract=NUMERIC_CONTRACT,token_id_remap=True);markers[name]=value
        elif name.endswith('run.json'):
            previous=json.loads(raw)
            dump(path,{'format':VERSION,'numeric_contract':NUMERIC_CONTRACT,'vocabulary_size':len(newv),'method':'ID remap only; unchanged token positions','input_archive':str(a.input),'previous_compilation':previous})
        else:path.write_bytes(raw)
    dump(a.output/'compiled-locations.json',locations);dump(a.output/'vocabulary.json',{'format':VERSION,'numeric_contract':NUMERIC_CONTRACT,'vocabulary':newv})
    report={'format':VERSION,'numeric_contract':NUMERIC_CONTRACT,'old_size':len(oldv),'new_size':len(newv),'removed':sorted(REMOVED_TOKENS),'splits':stats,'fixtures':fixtures,'coverage':sorted(covered),'only_changed_fields':['format','supervision.format','supervision.vocabulary','supervision.value_ids'],'positions_unchanged':True,'semantic_recompilation':False,'seconds':time.monotonic()-began,'archive_bytes':archive.stat().st_size}
    dump(a.report/'corpus-audit.json',report);dump(a.output/'contract-audit.json',report)
    for name,value in markers.items():dump(a.output/name,value)
    print(json.dumps({'status':'complete','records':sum(s['records'] for s in stats.values()),'seconds':report['seconds'],'archive_bytes':report['archive_bytes']}),flush=True)
if __name__=='__main__':main()
