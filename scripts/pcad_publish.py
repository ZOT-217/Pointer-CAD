"""Publish completed retained shards only to the isolated PCAD AOSS prefix."""
import argparse,json,shutil
from pathlib import Path

DESTINATION=Path('/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1.1')

def publish(final,output):
    if output.resolve()!=DESTINATION: raise ValueError('publication_is_confined_to_pcad_extended_v1')
    complete=json.loads((final/'complete.json').read_text())
    if complete['format']!='pcad-extended-v1.1': raise ValueError('wrong_derived_format')
    output.mkdir(parents=True,exist_ok=False);(output/'indexes').mkdir()
    retained=0
    for split in ('train','val','test'):
        with (output/'indexes'/f'{split}_records.jsonl').open('x') as target:
            for i,line in enumerate((final/f'{split}_records.jsonl').open()):
                row=json.loads(line);source=Path(row['path']).parent
                relative=Path('records')/split/f'{i:06d}';dest=output/relative
                shutil.copytree(source,dest) # Only new Native + supervision, no RGB/PC repacking.
                row['path']=str(relative/'supervision.json');target.write(json.dumps(row)+'\n');retained+=1
    if retained!=complete['retained']: raise ValueError('retained_index_count_changed')
    shutil.copyfile(final/'report.json',output/'report.json');shutil.copyfile(final/'filtered.jsonl',output/'filtered.jsonl')
    (output/'complete.json').write_text(json.dumps(complete,indent=2))
    print(json.dumps({'published_records':retained,'destination':str(output)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',type=Path,required=True);p.add_argument('--output',type=Path,default=DESTINATION);a=p.parse_args();publish(a.final,a.output)
