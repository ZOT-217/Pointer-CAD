"""Seven real records, bounded geometry and one quantized action per operation."""
import argparse,json,sys,math,time
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models/crs_pointercad'))
from token_v1 import compile_record,decode,ROLES,VERSION
from mixed500k_asset_reader import read_json
from unified_v1_cad import parse_certified_probe,execute_completed
from pointer_v06_cad_worker import state_from_prefix,lower_action_v03,empty_state,_geometry_record
from cadquery2crs.crs.geometry.curves import profile_edge,model_edge


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cohort',default='/mnt/afs/L202500475/experiments/pre500k-contract-freeze-20261103/configs/contract-cohort.json');ap.add_argument('--output',type=Path,required=True);ap.add_argument('--execute',action='store_true');ap.add_argument('--skip-curve-metrics',action='store_true',help='operation execution only; positional curve zip is not valid after loop reordering');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=json.load(open(a.cohort))['records'];report={'contract':VERSION,'numeric_ranges':ROLES,'records':[],'execution_protocol':'one quantized action per family from original GT prefix, no replacement of generated decisions','operations':{},'unsupported':[]};chosen={}
    # Choose the earliest real occurrence of each operation, minimizing prefix replay.
    for ri,row in enumerate(rows):
        s=read_json(row['assets']['existing_bplus'])['supervision']
        for b in s['command']['action_boundaries']:
            op=s['command']['operations'][b['action_index']]
            if isinstance(op,dict):op=op.get('operation',op.get('type',str(op)))
            if op not in chosen or b['action_index']<chosen[op][1]:chosen[op]=(ri,b['action_index'])
    for ri,row in enumerate(rows):
        s=read_json(row['assets']['existing_bplus'])['supervision'];raw=read_json(row['assets']['crs']);entry={'identity':row['identity']}
        try:
            p=compile_record(s);program=parse_certified_probe(p,s);entry.update(parser_success=True,tokens=len(p['value_ids']),legacy_atoms=len(s['command']['tokens']),actions=len(program.actions),max_action_tokens=max(b['end']-b['start'] for b in p['action_boundaries']),implicit_loops=p['implicit_loops'],fallbacks=p['explicit_loop_fallbacks'],quantization=p['quantization'],pointers=len(p['pointer_targets']))
            (a.output/(row['identity'][1]+'.tokens.json')).write_text(json.dumps(p,separators=(',',':')))
            # Curve error in local physical coordinates; OCC samples arc length.
            geometry=[]
            for ai,action in enumerate(program.actions):
                if a.skip_curve_metrics or action.op.value!='Sketch':continue
                # Reference-plane pointers need an actual prefix to lower; curve IR is self-contained.
                profiles=next(x for x in action.args if x.slot=='profiles')
                source=raw['features'][raw['sequence'][ai]['feature']]
                for profile,original in zip(profiles.items,source['profiles'].values()):
                    for loop,oldloop in zip(profile.value.loops,original['loops']):
                        for curve,oldcurve in zip(loop.curves,oldloop['profile_curves']):
                            newcurve=_geometry_record(curve)
                            if newcurve['type']!='NurbsCurve3D' and len(geometry)>=12:continue
                            try:
                                frame={'origin':dict(x=0,y=0,z=0),'x_axis':dict(x=1,y=0,z=0),'y_axis':dict(x=0,y=1,z=0),'z_axis':dict(x=0,y=0,z=1)}
                                edge=lambda c:model_edge(c) if c['type'] in ('Circle3D','Ellipse3D') else profile_edge(c,frame)
                                old=edge(oldcurve);new=edge(newcurve)
                                ps=old.positions([i/128 for i in range(129)]);qs=new.positions([i/128 for i in range(129)])
                                errors=[(x-y).Length for x,y in zip(ps,qs)]
                                g={'type':newcurve['type'],'action':ai,'occ_valid':new.isValid(),'arc_length_sample_max_mm':max(errors),'arc_length_sample_mean_mm':sum(errors)/len(errors),'length_relative_error':abs(new.Length()-old.Length())/max(old.Length(),1e-20)}
                                if newcurve['type']=='NurbsCurve3D':g.update(degree=newcurve['degree'],control_points=len(newcurve['control_points']),knots=len(newcurve['knots']),source_knot_max_error=max(abs(x-y) for x,y in zip(oldcurve['knots'],newcurve['knots'])))
                                geometry.append(g)
                            except Exception as e:geometry.append({'type':newcurve['type'],'action':ai,'error':repr(e)})
            entry['curve_geometry']=geometry
            if a.execute:
                source_path=a.output/(row['identity'][1]+'.source.json');source_path.write_text(json.dumps(raw))
                for op,(record_index,ai) in chosen.items():
                    if record_index!=ri:continue
                    started=time.monotonic();result={'sample':row['identity'][1],'action':ai}
                    try:
                        state=state_from_prefix(source_path,ai);b=p['action_boundaries'][ai]
                        vals=p['value_ids'][b['start']:b['end']];refs=p['entity_refs'][b['start']:b['end']]
                        new,roots=execute_completed(vals,refs,p['vocabulary'],state,final=ai==len(p['action_boundaries'])-1)
                        result.update(success=True,feature_type=new.features[new.sequence[-1]['feature']]['type'])
                    except Exception as e:result.update(success=False,error=repr(e))
                    result['seconds']=time.monotonic()-started;report['operations'][op]=result
                    (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'operation':op,**result}),flush=True)
        except Exception as e:
            entry.update(parser_success=False,error=repr(e));report['unsupported'].append({'identity':row['identity'],'error':repr(e)})
        report['records'].append(entry);(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(entry),flush=True)
    report['total_tokens']=sum(r.get('tokens',0) for r in report['records']);report['parser_success']=sum(r['parser_success'] for r in report['records']);report['executed_success']=sum(r['success'] for r in report['operations'].values());(a.output/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
