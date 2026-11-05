"""Record producer: canonical CRS/Native in, isolated normalized supervision out."""
import io,json,time,tempfile
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
from scripts.mixed500k_asset_reader import read_json,read_bytes,open_native
from . import VERSION
from .normalization import normalize
from .encoder import Encoder
from .grammar import encode,parse,tokens_from_ids
from .native import ARRAY_NAMES,transform_arrays,declared_arrays,FrozenState
from .runtime import State,Lowerer,key_dict,HANDLERS,ValidationContext


def dump(path,value): path.write_text(json.dumps(value,separators=(',',':'),allow_nan=False))

def new_body_native(row,body,global_transform,destination):
    """Only the unsampled terminal owner; import certified STEP, no CRS replay."""
    import cadquery as cq
    from cadquery2crs.adapters.pointercad.stage2_brep import prepare_native_snapshot
    from .runtime import plain
    with tempfile.TemporaryDirectory(prefix='pcad-terminal-') as tmp:
        locator=row['assets']['native_v2'].get('current-execution.step')
        if locator is None:
            meta=row['assets']['native_v2']['record.json']
            if 'path' in meta:
                locator={'path':str(Path(meta['path']).with_name('current-execution.step'))}
            else:
                # Archived Native packs omit STEP; reuse the certificate's exact
                # already validated source reference when still on primary AFS.
                certificate=read_json(row['assets']['native_v2']['geometry_certificate.json'])
                reference=Path(certificate['source_reference']['reference_step'])
                if not reference.is_relative_to('/mnt/afs/L202500475') or not reference.is_file():
                    raise ValueError('unsupported_asset:missing_certified_terminal_step_locator')
                locator={'path':str(reference)}
        path=Path(tmp)/'final.step';path.write_bytes(read_bytes(locator))
        shape=cq.importers.importStep(str(path)).val()
    from .native import sample_owner
    return sample_owner(shape,body,global_transform,destination)


def compile_record(row,destination):
    started=time.monotonic();destination=Path(destination);destination.mkdir(parents=True,exist_ok=False);native=destination/'native';native.mkdir()
    source=read_json(row['assets']['crs']);normalized,metadata=normalize(source)
    bindings=read_json(row['assets']['native_v2']['execution_bindings.json'])
    encoder=Encoder(normalized,metadata,bindings)
    actions=[];blocks={};latest_owner={};native_seconds=0.;max_bank=0
    validation=ValidationContext();committed_selections={}
    with open_native(row) as archive:
        for step,entry in enumerate(source['sequence']):
            payload,_=encode(encoder.action(entry['feature']))
            raw_state=json.loads(archive.read(f'step-{step:06d}/state.json'));view=json.loads(archive.read(f'step-{step:06d}/view.json'))
            state=FrozenState(raw_state,source,metadata)
            state.context.selections=committed_selections
            selected={e['position']:e['key'] for e in payload['pointer_targets']}
            tree,events=parse(tokens_from_ids(payload['value_ids']),selected,bind=state.bind)
            # Build all numeric geometry/defaults directly, including NURBS checks.
            lower=Lowerer(state);feature=lower.action(tree)
            committed_selections.update(lower.selections)
            validation.selections=committed_selections
            validation.references=dict(state.reference_data)
            # Reuse certified output bookkeeping for static validation only.
            # It never enters the decoder or model input; no full OCC replay.
            original=normalized['features'][entry['feature']]
            recorded={**feature,**{k:original[k] for k in ('name','body_outputs','bounding_box') if k in original}}
            handler=HANDLERS[feature['type']]
            handler.validate_structure(recorded,'$.action');handler.validate(recorded,'$.action',validation)
            fid=entry['feature'];validation.seen_features.add(fid)
            if feature['type']=='Sketch':
                validation.sketches[fid]=set(feature['profiles'])
                validation.profiles.update({pid:(fid,p) for pid,p in feature['profiles'].items()})
            validation.bodies.update({o['body']:fid for o in original.get('body_outputs',[])})
            if feature['type']=='Sketch':
                from cadquery2crs.crs.geometry.profiles import validate_profiles,profile_wires
                validate_profiles(feature['profiles'],'$.profiles')
                for profile in feature['profiles'].values(): profile_wires(profile,feature['transform'])
            banks={}
            # Source-only banks, independent of GT selection and generated position.
            for slot in ('BODY','RESULT_BODY','PROFILE','FACE','EDGE','PLANE','AXIS','PATH','ENTITY','PROJECT_SOURCE'):
                bank=state.bank(slot);banks[slot]=[key_dict(c) for c in bank];max_bank=max(max_bank,len(bank))
            begin=time.monotonic();owners=[]
            for owner in view['owners']:
                block=owner['block'];owners.append({'owner':owner['owner'],'block':block});latest_owner[owner['owner']]=block
                if block not in blocks:
                    info=json.loads(archive.read(f'payloads/{block}.json'))
                    with np.load(io.BytesIO(archive.read(f'payloads/{block}.npz')),allow_pickle=False) as packed:
                        arrays={n:packed[n] for n in ARRAY_NAMES}
                    arrays,transform=transform_arrays(arrays,info,raw_state,metadata['global'])
                    np.savez_compressed(native/f'{block}.npz',**arrays);dump(native/f'{block}.json',{**info,'transform':transform,'production':'transformed_existing_native'})
                    blocks[block]=info
            arrays,declared=declared_arrays(state.profile_data,state.reference_data)
            np.savez_compressed(native/f'declared-{step:06d}.npz',**arrays)
            snapshot={'step_index':step,'owners':owners,'candidate_banks':banks,**declared}
            # Direct datum/point/plane parameters; curve/profile arrays remain variable length.
            snapshot['parameter_candidates']=[{'key':key_dict(c),'geometry':c.geometry} for c in state.candidates(__import__('cadquery2crs.representation.ir',fromlist=['RefKind']).RefKind.WORLD_DATUM)]
            dump(native/f'state-{step:06d}.json',snapshot);native_seconds+=time.monotonic()-begin
            actions.append({**payload,'action_index':step,'operation':entry['type'],'snapshot':f'native/state-{step:06d}.json'})
    # Native V2 stores pre-action snapshots; terminal requires the final owner too.
    all_bodies=[o['body'] for entry in source['sequence'] for o in source['features'][entry['feature']].get('body_outputs',[])]
    missing=[b for b in all_bodies if b not in latest_owner]
    if missing:
        if len(missing)!=1 or source['result_bodies']!=[{'body':missing[0]}]:
            raise ValueError('unsupported_asset:terminal_multiple_or_unselected_unsampled_bodies')
        begin=time.monotonic();block='terminal';new_body_native(row,missing[0],metadata['global'],native/block);latest_owner[missing[0]]=block;native_seconds+=time.monotonic()-begin
    terminal,_=encode(encoder.terminal(),terminal=True);step=len(actions)
    terminal_bank=[{'kind':'BODY','owner':b,'local_index':0} for b in all_bodies]
    if len({str(e['key']) for e in terminal['pointer_targets']})!=len(terminal['pointer_targets']): raise ValueError('duplicate_terminal_body')
    max_bank=max(max_bank,len(terminal_bank))
    dump(native/f'state-{step:06d}.json',dict(step_index=step,owners=[dict(owner=b,block=latest_owner[b]) for b in all_bodies],candidate_banks={'RESULT_BODY':terminal_bank},profiles={},references={},parameter_candidates=[]))
    terminal.update(action_index=step,operation='Terminal',snapshot=f'native/state-{step:06d}.json')
    output=dict(format=VERSION,record_key=row['record_key'],source=row['source'],split=row['split'],identity=row['identity'],normalization=metadata,
        actions=actions,terminal=terminal,assets={'rgb':row['assets']['rgb']})
    dump(destination/'supervision.json',output)
    lengths=[len(a['value_ids']) for a in [*actions,terminal]]
    return dict(record_key=row['record_key'],source=row['source'],split=row['split'],actions=len(actions),operation_histogram=row['operation_histogram'],status='retained',
                tokens=sum(lengths),action_lengths=lengths,max_candidate_bank=max_bank,native_seconds=native_seconds,native_blocks_transformed=len(blocks),native_terminal_sampled=len(missing),seconds=time.monotonic()-started)
