import json
from pathlib import Path
from copy import deepcopy
from scripts.mixed500k_asset_reader import read_json
from scripts.pcad_pilot import run
from pcad_extended.pruning import prune,remap_bindings
from pcad_extended.normalization import normalize
from pcad_extended.encoder import Encoder
from pcad_extended.grammar import tokens_from_ids
from cadquery2crs.crs.contexts import ValidationContext
from cadquery2crs.crs.geometry.selection import validate_source,world_datum_geometry
out=Path('outputs/pcad_extended_v1_1/reconciliation')
rows=Path('configs/pcad_extended_v1_1/pilot.jsonl').read_text().splitlines()
row=json.loads(rows[6]);result=run(row)
(out/'real-execution.json').write_text(json.dumps(result,indent=2))
assert result['status']=='retained',result.get('reason')
assert tokens_from_ids(result['actions_data'][0]['value_ids'])[:2]==['<ss>','<pface>']
report=dict(record_key=result['record_key'],status=result['status'],normalization=result['normalization'],
 evidence=result['evidence'],result_bodies=result['result_bodies'],
 plane_event=result['actions_data'][0]['pointer_targets'][0],
 plane_source=result['executed_crs']['features']['sketch_000001']['reference_plane']['source'],
 mapping='XZ plane origin translated within its own plane; canonical origin preserves the plane locus and WorldDatum identity')
(out/'real-execution-summary.json').write_text(json.dumps(report,indent=2))
# A second existing row is inspected and validated only, with no OCC replay.
row=json.loads(rows[4]);original=read_json(row['assets']['crs']);before=deepcopy(original);source,_=prune(original);doc,meta=normalize(source)
f=doc['features'][doc['sequence'][0]['feature']];use=f['reference_plane'];g=doc['selections'][use['selection']]
try:
 validate_source(use['source'],g,use['selection'],'$.source',ValidationContext())
 validation_error=None
except Exception as e:validation_error=f'{type(e).__name__}:{e}'
try:
 Encoder(doc,meta,{}).reference(use,'$.features.sketch_000001.reference_plane','PLANE');compiler_error=None
except Exception as e:compiler_error=f'{type(e).__name__}:{e}'
assert original==before and validation_error and compiler_error
blocker=dict(record_key=row['record_key'],global_transform=meta['global'],source_datum=use['source'],normalized_geometry=g['geometry'],
 fixed_model_datum=world_datum_geometry(use['source']['name']),crs_validation_error=validation_error,compiler_error=compiler_error,
 occ_replay=False,canonical_source_unchanged=True)
(out/'normal-offset-blocker.json').write_text(json.dumps(blocker,indent=2))
print(json.dumps(dict(executed=report,blocked=blocker),indent=2))
