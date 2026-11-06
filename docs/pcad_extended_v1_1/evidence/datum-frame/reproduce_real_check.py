import json
from pathlib import Path
from copy import deepcopy
from scripts.mixed500k_asset_reader import read_json
from scripts.pcad_pilot import run
from pcad_extended.pruning import prune
from pcad_extended.normalization import normalize
from pcad_extended.datum_frame import model_datum,source_geometry
from pcad_extended.runtime import State,candidate_snapshot
from pcad_extended.native import FrozenState
from cadquery2crs.crs.geometry.selection import world_datum_geometry,geometry_equivalent,LENGTH_GRID

out=Path('outputs/pcad_extended_v1_1/datum-frame')
out.mkdir(parents=True,exist_ok=True)
row=json.loads(Path('configs/pcad_extended_v1_1/pilot.jsonl').read_text().splitlines()[4])
original=read_json(row['assets']['crs']);unchanged=deepcopy(original)
source,_=prune(original);_,metadata=normalize(source);transform=metadata['global']
result=run(row)
(out/'real-execution-full.json').write_text(json.dumps(result,indent=2))
assert result['status']=='retained',result.get('reason')
f=result['executed_crs']['features']['sketch_000001'];use=f['reference_plane'];selection=result['executed_crs']['selections'][use['selection']]
assert use['source']=={'type':'WorldDatum','name':'XY'}
assert geometry_equivalent(selection['geometry'],model_datum('XY',transform))
assert geometry_equivalent(source_geometry(selection['geometry'],transform),world_datum_geometry('XY'))
assert result['actions_data'][0]['pointer_targets'][0]['key']['kind']=='WORLD_DATUM'
live=State(global_transform=transform);frozen=FrozenState({'step_index':0,'candidates':{}},source,metadata)
assert candidate_snapshot(live)==candidate_snapshot(frozen)
assert original==unchanged
summary=dict(record_key=result['record_key'],status='ACCEPT',global_transform=transform,
 actions=result['evidence'],result_bodies=result['result_bodies'],plane_pointer=result['actions_data'][0]['pointer_targets'][0],
 crs_source=use['source'],model_geometry=selection['geometry'],inverse_geometry=source_geometry(selection['geometry'],transform),
 geometry_tolerance=LENGTH_GRID,round_trip_valid=True,teacher_live_datum_views_equal=True,
 all_three_model_datums={name:model_datum(name,transform) for name in ('XY','YZ','XZ')},
 canonical_source_unchanged=True,native_assets_regenerated=False)
(out/'real-execution.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
