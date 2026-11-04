"""Targeted dimension-relative interpretation of frozen numeric repair evidence."""
import json,math
from pathlib import Path
from repair_token_v1_compare import curves_at,codec
from repair_token_v1_geometry import edge,install_exact_knot_constructor
from mixed500k_asset_reader import read_json
OLD=Path('/mnt/afs/L202500475/Pointer-CAD-unified-token-numeric-sketch-20261104/outputs/numeric_repair')
OUT=Path('/mnt/afs/L202500475/experiments/unified-token-final-integration-20261104/precision.json')
def sizes(ps):return [1000*(max(p[j] for p in ps)-min(p[j] for p in ps)) for j in range(len(ps[0]))]
def points(obj):
    if isinstance(obj,dict):
        if set(obj)=={'x','y','z'}:yield [obj[x] for x in ('x','y','z')]
        else:
            for k,v in obj.items():
                if k not in ('x_axis','y_axis','z_axis','normal','direction'):yield from points(v)
    elif isinstance(obj,list):
        for v in obj:yield from points(v)
def main():
    details=json.loads((OLD/'coordinate-comparison-frozen-detail.json').read_text());cohort=json.loads((OLD/'cohort.json').read_text());out={'protocol':'Existing frozen C metrics; no quantization search. Loop extents include control points; record dimension is union of certified feature bounding boxes.' ,'coordinates':[],'nurbs':[]}
    for name in ('sample-74023','sample-45011','sample-33896','cadevolve-100k-3e44783c8d7afe57812a645b'):
        row=next(r for r in cohort if r['identity'][1]==name);worst=max((d for d in details if d['identity']==row['identity']),key=lambda d:d['approaches']['C']['max_error_mm']);s=read_json(row['assets']['existing_bplus'])['supervision'];raw=read_json(row['assets']['crs'])
        pos,ori,cs=next(c for c in curves_at(s['command']['tokens']) if c[0]==worst['position']);ps=[p for k,d in cs for p in d['points']];local=sizes(ps);bps=[p for f in raw['features'].values() for p in points(f.get('bounding_box',{}))];record=sizes(bps) if bps else sizes(list(points(raw['features'])))
        chords=[1000*codec.distance(*codec.endpoints(c)) for c in cs if codec.endpoints(c)];m=worst['approaches']['C'];err=m['max_error_mm'];shape=m['max_local_error_mm']
        compiled=codec.compile_record(s);decoded,_=codec.decode(compiled['value_ids'],compiled['entity_refs'],compiled['vocabulary']);ordinal=s['command']['tokens'][:pos].count('<sl>');newpos=[i for i,t in enumerate(decoded) if t=='<sl>'][ordinal];newcs=next(c for c in curves_at(decoded) if c[0]==newpos)[2]
        vertices=lambda curves:[p for k,d in curves for p in (d['points'][:1] if k in ('<line>','<arc>') else d['points'][:-1])]
        oldv,newv=vertices(cs),vertices(newcs);assert len(oldv)==len(newv)
        actual=min(max(codec.distance(x,y)*1000 for x,y in zip(oldv,newv[i:]+newv[:i])) for i in range(len(newv)))
        out['coordinates'].append({'actual_production_max_vertex_error_mm':actual,'identity':row['identity'],'source_position':pos,'loop_dimensions_mm':local,'record_dimensions_mm':record,'min_curve_chord_mm':min(chords),'max_error_mm':err,'translation_removed_error_mm':shape,'error_over_loop_max_dimension':err/max(local),'shape_error_over_loop_max_dimension':shape/max(local),'error_over_record_max_dimension':err/max(record),'shape_error_over_min_chord':shape/min(chords) if min(chords)>0 else None,'source_evidence':str(OLD/'coordinate-comparison-frozen-detail.json')})
    install_exact_knot_constructor()
    rows=json.loads((OLD/'nurbs-extra-cohort.json').read_text());rows=rows.get('records',rows) if isinstance(rows,dict) else rows
    for name,ci,err in [('sketched_462de491_84189',4,.662839252),('profiled_462d5f56_50082',6,.294325056)]:
        row=next(r for r in rows if name in str(r['identity']));raw=read_json(row['assets']['crs']);f=raw['features'][raw['sequence'][0]['feature']];profile=next(iter(f['profiles'].values()));curves=[c for l in profile['loops'] for c in l['profile_curves']];c=curves[ci];dims=sizes(list(points(c)));boxes=[edge(x).BoundingBox() for x in curves];pd=[max(getattr(b,j+"max") for b in boxes)-min(getattr(b,j+"min") for b in boxes) for j in ("x","y","z")]
        out['nurbs'].append({'identity':row['identity'],'curve':ci,'corresponding_point_error_mm':err,'control_polygon_dimensions_mm':dims,'profile_dimensions_mm':pd,'error_over_curve_max_dimension':err/max(dims),'error_over_profile_max_dimension':err/max(pd),'source_evidence':str(OLD/'nurbs-additional.json')})
    OUT.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
