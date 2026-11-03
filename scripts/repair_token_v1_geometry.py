"""Bounded OCC checks of every decoded Sketch profile; no Native rebuild/prefix replay."""
import argparse,collections,json,math,sys,time
from pathlib import Path
from repair_token_v1_probe import ROOT,OUT,load_baseline
from mixed500k_asset_reader import read_json
from unified_v1_cad import parse_certified_probe
from pointer_v06_cad_worker import _geometry_record
import token_v1 as codec
from sketch_v22_occ import install_exact_knot_constructor
from cadquery2crs.crs.geometry.profiles import profile_wires
from cadquery2crs.crs.geometry.curves import profile_edge,model_edge
import cadquery as cq
FRAME={'origin':dict(x=0,y=0,z=0),'x_axis':dict(x=1,y=0,z=0),'y_axis':dict(x=0,y=1,z=0),'z_axis':dict(x=0,y=0,z=1)}

def faces(profile):
    outer,inners=profile_wires(profile,FRAME);face=cq.Face.makeFromWires(outer,inners)
    return {'valid':face.isValid(),'closed':all(w.IsClosed() for w in [outer,*inners]),'area_mm2':face.Area()}

def edge(c):return model_edge(c) if c['type'] in ('Circle3D','Ellipse3D') else profile_edge(c,FRAME)

def metrics(a,b):
    old,new=edge(a),edge(b);params=[i/128 for i in range(129)];errors=[(p-q).Length for p,q in zip(old.positions(params),new.positions(params))]
    ds=[cq.Vertex.makeVertex(*p.toTuple()).distance(y) for x,y in ((old,new),(new,old)) for p in x.positions([i/32 for i in range(33)])]
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    x,y=BRepAdaptor_Curve(old.wrapped),BRepAdaptor_Curve(new.wrapped)
    pe=[x.Value(x.FirstParameter()+u*(x.LastParameter()-x.FirstParameter())).Distance(y.Value(y.FirstParameter()+u*(y.LastParameter()-y.FirstParameter()))) for u in params]
    result={'valid':new.isValid(),'point_to_curve_max_mm':max(ds),'arc_length_corresponding_max_mm':max(errors),'arc_length_corresponding_mean_mm':sum(errors)/len(errors),'parameter_corresponding_max_mm':max(pe),'relative_length_error':abs(new.Length()-old.Length())/max(old.Length(),1e-20)}
    if a['type']=='NurbsCurve3D':
        ka,kb=a['knots'],b['knots'];da,db=list(dict.fromkeys(ka)),list(dict.fromkeys(kb));ca,cb=collections.Counter(ka),collections.Counter(kb)
        result.update(degree=b['degree'],poles=len(b['control_points']),expanded_knots=len(kb),distinct_knots_before=len(da),distinct_knots_after=len(db),collisions=len(da)-len(db),multiplicity_preserved=list(ca.values())==list(cb.values()),strict_distinct_order=all(x<y for x,y in zip(db,db[1:])),periodic=a['is_periodic'],non_unit_weights=any(w!=1 for w in a['weights']),normalized_knot_max_error=max(abs((x-ka[0])/(ka[-1]-ka[0])-(y-kb[0])/(kb[-1]-kb[0])) for x,y in zip(ka,kb)))
    return result

def check(row,do_metrics=True):
    result={k:row[k] for k in ('record_key','identity','split','cohort')};issues=[];nurbs=[];profiles=[]
    try:
        s=read_json(row['assets']['existing_bplus'])['supervision'];raw=read_json(row['assets']['crs']);p=codec.compile_record(s);program=parse_certified_probe(p,s)
        result.update(parser_success=True,tokens=len(p['value_ids']),actions=len(program.actions))
        for ai,action in enumerate(program.actions):
            if action.op.value!='Sketch':continue
            originals=list(raw['features'][raw['sequence'][ai]['feature']]['profiles'].values())
            ps=next(x for x in action.args if x.slot=='profiles')
            for pi,(profile,original) in enumerate(zip(ps.items,originals)):
                decoded={'loops':[{'id':l.loop_id,'is_outer':l.is_outer,'orientation':l.orientation,'profile_curves':[_geometry_record(c) for c in l.curves]} for l in profile.value.loops],'properties':{}}
                entry={'action':ai,'profile':pi}
                for name,pr in [('source',original),('decoded',decoded)]:
                    try:entry[name]=faces(pr)
                    except Exception as e:entry[name]={'error':repr(e),'valid':False,'closed':False}
                profiles.append(entry)
                if not entry['decoded']['valid'] or not entry['decoded']['closed']:issues.append(entry)
                if do_metrics:
                    for li,(a,b) in enumerate(zip(original['loops'],decoded['loops'])):
                        for ci,(old,new) in enumerate(zip(a['profile_curves'],b['profile_curves'])):
                            if old['type']!='NurbsCurve3D':continue
                            m={'action':ai,'profile':pi,'loop':li,'curve':ci}
                            try:m.update(metrics(old,new))
                            except Exception as e:m['error']=repr(e)
                            nurbs.append(m)
        result.update(geometry_success=not issues,profiles=profiles,issues=issues,nurbs=nurbs)
    except Exception as e:result.update(parser_success=False,geometry_success=False,error=repr(e))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',default='train');ap.add_argument('--tag',default='geometry');ap.add_argument('--only');ap.add_argument('--no-metrics',action='store_true');a=ap.parse_args();install_exact_knot_constructor();results=[]
    for row in json.load(open(OUT/'cohort.json')):
        if a.split!='all' and row['split']!=a.split:continue
        if a.only and row['identity'][1]!=a.only:continue
        r=check(row,not a.no_metrics);results.append(r);(OUT/(a.tag+'.json')).write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('profiles','nurbs')}),flush=True)
    print('SUMMARY',collections.Counter((r['cohort'],r['geometry_success']) for r in results))
if __name__=='__main__':main()
