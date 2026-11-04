"""Remove only the explicitly superseded incomplete Unified-v1 output after readback."""
import argparse,json,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--publication',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();receipt=json.loads(a.publication.read_text())
    final=Path('/mnt/aoss/cad-mllm-stageone/supervision/mixed500k-v3-unified-token-final-20261104')
    assert receipt['destination']==str(final) and receipt['sha256_readback']
    for split in ('train','val','test'):
        c=json.loads((final/split/'complete.json').read_text());assert c['failed']==0 and c['mode']=='production'
    removed=[]
    for root in (Path('/mnt/afs/L202500475/supervision'),Path('/mnt/aoss/cad-mllm-stageone/supervision')):
        old=root/'mixed500k-v3-unified-token-v1-20261103'
        if not old.exists():continue
        assert not old.is_symlink() and {x.name for x in old.iterdir() if x.is_dir()}=={'train','val','test'}
        evidence={}
        for split in ('train','val','test'):
            assert not (old/split/'complete.json').exists()
            evidence[split]=json.loads((old/split/'incomplete.json').read_text())
            assert evidence[split]['failed']>0
        # Persist the old completion/failure receipts, not duplicate old token data.
        removed.append({'path':str(old),'incomplete_receipts':evidence})
        a.report.write_text(json.dumps({'planned_removal':removed},indent=2))
        shutil.rmtree(old);assert not old.exists()
    original=Path('/mnt/afs/L202500475/supervision/mixed500k-v3-sketch-v22-contract-20261103')
    assert all((original/s/'complete.json').is_file() for s in ('train','val','test'))
    result={'removed':removed,'original_sketch_v22_preserved':True,'canonical_assets_modified':False};a.report.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
