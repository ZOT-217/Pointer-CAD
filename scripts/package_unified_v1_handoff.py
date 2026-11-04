"""Compact review package: patches, changed source, tests, evidence; no raw assets."""
import gzip,hashlib,json,os,shutil,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXP=Path('/mnt/afs/L202500475/experiments/unified-token-final-integration-20261104')
DATA=Path('/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-final-20261104')
AOSS=Path('/mnt/aoss/cad-mllm-stageone/handoffs/unified-token-final-integration-20261104')
BASE='274d22c2359741b179dbf8210605e107facaf4a5'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    env=dict(os.environ,GIT_CONFIG_GLOBAL=str(EXP/'gitconfig'))
    def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,env=env)
    if git('status','--porcelain').strip():raise ValueError('source must be clean and committed')
    if not json.loads((EXP/'cleanup.json').read_text()).get('original_sketch_v22_preserved'):raise ValueError('wait for post-publication cleanup receipt')
    head=git('rev-parse','HEAD').decode().strip();stage=EXP/('handoff-'+head[:12]);stage.mkdir(exist_ok=False)
    def put(src,relative):
        target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
    changed=git('diff','--name-only',BASE,head).decode().splitlines()
    for path in changed:
        if (ROOT/path).is_file():put(ROOT/path,Path('source')/path)
    for path in ROOT.glob('tests/test_*'):
        if path.name in {'test_token_v1.py','test_token_v1_numeric_repair.py','test_token_v1_selection.py','test_pointer_selection.py','test_pointer_topology.py','test_pointer_v06_inference.py','test_pointer_v06_consumer.py','test_pointer_v06_batch2_ddp.py','test_pointer_v05_ddp.py','test_unified_integration.py','test_unified_final_evaluation.py'}:put(path,Path('source/tests')/path.name)
    put(ROOT/'scripts/run_unified.sh','source/scripts/run_unified.sh')
    (stage/'combined.patch').write_bytes(git('diff','--binary',BASE,head));(stage/'HEAD.txt').write_text(head+'\n');(stage/'changed-files.txt').write_text('\n'.join(changed)+'\n');(stage/'commits.txt').write_bytes(git('log','--reverse','--format=%H %s',BASE+'..'+head))
    (stage/'patches').mkdir();subprocess.check_call(['git','format-patch',BASE+'..'+head,'-o',str(stage/'patches')],cwd=ROOT,env=env,stdout=subprocess.DEVNULL)
    for name in ('BASE.json','REPORT.md','HANDOFF.md','REPRODUCTION.md','combined-validation.json','compiled-cohort.json','precision.json','publication.json','cleanup.json','evaluator-infrastructure.json'):
        put(EXP/name,Path('evidence')/name)
    for sub in ('real-cpu-final','cache-parity','live-banks','execution-final','metadata','pointer','val-cpu-probe'):
        for name in ('report.json','audit.json','targeted-summary.json','actions.jsonl'):
            src=EXP/sub/name
            if src.is_file():put(src,Path('evidence')/sub/name)
    for src in (EXP/'logs').glob('*.log'):put(src,Path('logs')/src.name)
    for src in (DATA/'topology').rglob('*.json'):put(src,Path('topology')/src.relative_to(DATA/'topology'))
    put(DATA/'production-report.json','evidence/production-report.json')
    for split in ('train','val','test'):
        put(DATA/split/'complete.json',Path('evidence/production')/split/'complete.json')
        put(DATA/split/'run.json',Path('evidence/production')/split/'run.json')
    for src,relative in ((ROOT/'outputs/numeric_repair/cohort.json','cohorts/numeric-201.json.gz'),(EXP/'contract-canonical-index.jsonl','cohorts/contract-canonical-index.jsonl.gz'),(ROOT/'cohort/pointer-manifest.json','cohorts/pointer-manifest.json.gz'),(ROOT/'cohort/pointer-selection.json','cohorts/pointer-selection.json.gz')):
        target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True)
        with src.open('rb') as f,gzip.open(target,'wb') as g:shutil.copyfileobj(f,g)
    previous=Path('/mnt/afs/L202500475/Pointer-CAD-unified-token-numeric-sketch-20261104/outputs/numeric_repair')
    for name in ('coordinate-comparison-frozen-detail.json','nurbs-additional.json','nurbs-extra-cohort.json'):put(previous/name,Path('evidence/reused-numeric')/name)
    saved=Path(json.loads((EXP/'session-saves/latest.json').read_text())['path'])
    for src in saved.rglob('*'):
        if src.is_file():put(src,Path('session-state')/src.relative_to(saved))
    manifest={str(p.relative_to(stage)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in stage.rglob('*') if p.is_file()};(stage/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    archive=EXP/f'unified-token-final-{head[:12]}.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:tar.add(stage,arcname=stage.name)
    AOSS.mkdir(parents=True,exist_ok=True);destination=AOSS/archive.name
    if destination.exists():raise FileExistsError(destination)
    shutil.copyfile(archive,destination);digest=sha(archive);assert sha(destination)==digest
    # Independently parse the read-back tar index and its embedded manifest.
    with tarfile.open(destination,'r:gz') as tar:
        data=json.load(tar.extractfile(stage.name+'/MANIFEST.json'));assert data==manifest
    receipt={'head':head,'base':BASE,'local_archive':str(archive),'aoss_archive':str(destination),'sha256':digest,'bytes':archive.stat().st_size,'packaged_files':len(manifest)+1,'readback':'full archive SHA256 and embedded manifest','raw_assets_or_checkpoints_packaged':False}
    (EXP/'handoff-receipt.json').write_text(json.dumps(receipt,indent=2));(AOSS/'LATEST.json').write_text(json.dumps(receipt,indent=2));assert sha(EXP/'handoff-receipt.json')==sha(AOSS/'LATEST.json');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
