import json
from pathlib import Path
from copy import deepcopy
from scripts.mixed500k_asset_reader import read_json
from pcad_extended.pruning import prune
from scripts.pcad_pilot import run
out=Path('outputs/pcad_extended_v1_1/audit-fix/sketch-fixture');out.mkdir(exist_ok=False)
row=json.loads(Path('configs/pcad_extended_v1_1/pilot.jsonl').read_text().splitlines()[18])
source=read_json(row['assets']['crs']);fixture=deepcopy(source)
sketch=next(f for f in fixture['features'].values() if f['type']=='Sketch')
sketch['profiles']['profile_999999']=deepcopy(next(iter(sketch['profiles'].values())))
sketch['references']['reference_999999']=deepcopy(next(iter(sketch['references'].values())))
crs=out/'fixture-crs.json';crs.write_text(json.dumps(fixture))
original_key=row['record_key'];row['record_key']='unused-sketch-fixture:'+original_key
row['assets']['crs']={'path':str(crs.resolve())};row['output_record']='records/000000'
(out/'manifest.jsonl').write_text(json.dumps(row)+'\n')
result=run(row);(out/'execution.json').write_text(json.dumps(result,indent=2))
summary={k:result[k] for k in ('status','pruning','retained_actions','evidence','result_bodies') if k in result}
summary.update(kind='real_record_derived_unused_sketch_declarations_fixture',source_record=original_key,canonical_source_changed=False)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))
assert result['status']=='retained',result.get('reason')
assert result['pruning']['removed_profiles']==['profile_999999']
assert result['pruning']['removed_references']==['reference_999999']
