"""Build a small exact-incidence receipt from ONE committed source prefix.

Uses no current/future selections and never rebuilds Native tensors or banks.
Run with the existing CAD Python environment.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

sys.path.insert(0, '/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src')
from pointer_v06_cad_worker import state_from_prefix
from unified_v1_topology import adjacent_face_keys
from cadquery2crs.adapters.pointercad.stage2_brep import _plain
from cadquery2crs.representation.ir import RefKind


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--sample',required=True);p.add_argument('--action',type=int,required=True)
    p.add_argument('--output-root',type=Path,required=True);a=p.parse_args();started=time.monotonic()
    selection=json.loads(a.selection.read_text())
    matches=[r for name in ('records','development_records') for r in selection.get(name,[]) if r['identity'][1]==a.sample]
    if len(matches)!=1:raise ValueError('sample must identify one source record')
    row=matches[0];root=Path(row['native_record']).parent
    with ZipFile(root/'record.pack') as pack:
        source=json.loads(pack.read(f'step-{a.action:06d}/state.json'))
        view=json.loads(pack.read(f'step-{a.action:06d}/view.json'))
        loose=[key for owner in view['owners'] for key in json.loads(pack.read(f"payloads/{owner['block']}.json"))['keys'][2]]
    state=state_from_prefix(row['crs'],a.action)
    keytuple=lambda key:(key['kind'],key['owner'],key['local_index'])
    # Exact semantic mapping to the existing source bank, not transient OCC order.
    for kind in (RefKind.EDGE,RefKind.FACE):
        current={keytuple(_plain(c.key)):_plain(c.geometry) for c in state.candidates(kind,include_historical=True)}
        expected={keytuple(c['key']):c['geometry'] for c in source['candidates'][kind.value]}
        if current!=expected:raise ValueError(f'replayed {kind.value} CandidateKeys/geometries differ from certified source')
    entries=[];unresolved=[]
    for edge in loose:
        try: entries.append(dict(edge=edge,faces=adjacent_face_keys(state,edge)))
        except ValueError as e: unresolved.append(dict(edge=edge,error=str(e)))
    receipt=dict(format='unified-pointer-exact-incidence-v1',identity=row['identity'],action_index=a.action,
        execution_id=row['execution_id'],source_crs_sha256=row['crs_sha256'],source_pack_sha256=row['record_pack_sha256'],
        method='committed-prefix OCC ancestors + unique isSame FACE -> source CandidateKey; full EDGE/FACE key+geometry equality',
        entries=entries,unresolved=unresolved,seconds=time.monotonic()-started)
    dest=a.output_root/row['identity'][0]/row['identity'][1]/f'step-{a.action:06d}.json'
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(path=str(dest),resolved=len(entries),unresolved=len(unresolved),seconds=receipt['seconds'])),flush=True)


if __name__=='__main__':main()
