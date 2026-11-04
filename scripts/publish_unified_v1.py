"""Publish final compiled supervision; reuse immutable original assets by reference."""
import argparse,concurrent.futures,hashlib,json,shutil,time
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def copy(job):
    src,dst=job
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if digest(src)!=digest(dst):raise ValueError('existing publication differs: '+str(dst))
    else:shutil.copyfile(src,dst)
    if dst.stat().st_size!=src.stat().st_size:raise ValueError('copy size mismatch')
    return src.stat().st_size

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--readback-only',action='store_true',help='resume verification of already copied files; all membership/size/hash checks still apply');a=p.parse_args();started=time.monotonic()
    stats=json.loads((a.source/'production-report.json').read_text());a.destination.mkdir(parents=True,exist_ok=True)
    files=[x for x in a.source.rglob('*') if x.is_file() and x.name not in ('complete.json','publication.json')];size=0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs=((f,a.destination/f.relative_to(a.source)) for f in files)
        def check_size(job):
            src,dst=job
            n=src.stat().st_size
            if dst.stat().st_size!=n:raise ValueError('readback size mismatch: '+str(dst))
            return n
        for n,b in enumerate(pool.map(check_size if a.readback_only else copy,jobs),1):
            size+=b
            if n%1000==0:print(json.dumps({'verified' if a.readback_only else 'copied':n,'bytes':size}),flush=True)
    assert digest(a.source/'production-report.json')==digest(a.destination/'production-report.json')
    checked=[]
    for split,s in stats['splits'].items():
        rows=[json.loads(l) for l in (a.destination/split/'records.jsonl').read_text().splitlines()]
        assert len(rows)==s['records'] and sum(r['actions'] for r in rows)==s['actions']
        names={'records.jsonl','run.json',rows[0]['path'],rows[-1]['path']}
        names|={r['path'] for r in rows if r['record_key'] in (s['longest_action']['record_key'],s['largest_input']['record_key'])}
        names|={r['path'] for r in sorted(rows,key=lambda r:hashlib.sha256(r['record_key'].encode()).hexdigest())[:8]}
        for name in sorted(names):
            src=a.source/split/name;dst=a.destination/split/name;sha=digest(src)
            assert digest(dst)==sha;checked.append({'path':split+'/'+name,'sha256':sha})
        # Every file size was checked above using bounded parallel I/O.
        # Avoid a second sequential walk over tens of thousands of AOSS stats.
        # Completion markers are published last, after record and index readback.
        copy((a.source/split/'complete.json',a.destination/split/'complete.json'))
        assert digest(a.source/split/'complete.json')==digest(a.destination/split/'complete.json')
    for f in (a.source/'topology').rglob('*.json'):
        assert digest(f)==digest(a.destination/f.relative_to(a.source))
    report={'source':str(a.source),'destination':str(a.destination),'resumed_readback':a.readback_only,'files':len(files)+3,'bytes_excluding_completion_markers':size,'seconds':time.monotonic()-started,'membership_readback':'all Train/Val/Test index entries and counts','file_size_readback':'all compiled records','sha256_readback':checked,'topology_readback':'all receipts','raw_assets_copied':False}
    a.report.write_text(json.dumps(report,indent=2));(a.destination/'publication.json').write_text(json.dumps(report,indent=2));assert digest(a.report)==digest(a.destination/'publication.json');print(json.dumps(report))
if __name__=='__main__':main()
