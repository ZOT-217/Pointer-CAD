"""Train-only A/B/C/D coordinate diagnostic. D uses target extent, never production."""
import collections,copy,json,math
from repair_token_v1_geometry import OUT,FRAME,faces,codec,read_json,install_exact_knot_constructor

def q(x,role):return codec.dequantize(codec.quantize(x,role),role)
def pt(x):return dict(x=x[0],y=x[1],z=0.)
def curves_at(tokens):
    for i,t in enumerate(tokens):
        if t!='<sl>':continue
        c=codec.Atoms(tokens,i+1);ori='NoneLoopOrientation'
        if c.tokens[c.i]=='<or>':c.i+=1;ori=c.take()
        cs=[]
        try:
            while c.tokens[c.i]=='<sx>':cs.append(c.curve())
            cs=codec.ordered_loop(cs)
            ends=[codec.endpoints(x) for x in cs]
            if not cs or any(x is None for x in ends):continue
            if not all(codec.distance(a[1],b[0])<=1e-12 for a,b in zip(ends,ends[1:]+ends[:1])):continue
            if any(k=='<arc>' and (abs(codec.distance(d['points'][0],d['points'][2])-codec.distance(d['points'][1],d['points'][2]))>1e-12 or codec.distance(*d['points'][:2])<=1e-14) for k,d in cs):continue
            yield i,ori,cs
        except ValueError:continue

def run_loop(cs,ori,mode,diagnostic_scale,diagnostic_center):
    if mode=='C':cs=codec.choose_loop_start(cs,None)
    ps=[p for k,d in cs for p in (d['points'][:1] if k in ('<line>','<arc>') else d['points'][:-1])]
    origin=ps[0];anchor=[q(x,'length') for x in origin];previous=anchor;new=[]
    center=diagnostic_center;scale=diagnostic_scale;source_previous=origin
    for p in ps:
        if mode=='A':v=[q(x,'length') for x in p]
        elif mode=='B':v=[a+q(x-o,'delta') for a,x,o in zip(anchor,p,origin)]
        elif mode=='C':
            v=anchor if not new else [a+q(b+x-o-a,'delta') for a,b,x,o in zip(previous,anchor,p,origin)]
        else:v=[c+scale*q((x-c)/scale,'direction') for c,x in zip(center,p)]
        new.append(v);previous=v;source_previous=p
    errors=[codec.distance(p,v)*1000 for p,v in zip(ps,new)]
    translation=[a-o for a,o in zip(anchor,origin)] if mode in ('B','C') else [0,0]
    relative=[codec.distance([x+t for x,t in zip(p,translation)],v)*1000 for p,v in zip(ps,new)]
    groups=collections.defaultdict(set)
    for p,v in zip(ps,new):groups[tuple(v)].add(tuple(p))
    def count_collisions(pairs):
        groups=collections.defaultdict(list)
        for p,v in pairs:
            if not any(codec.distance(p,x)<=1e-12 for x in groups[tuple(v)]):groups[tuple(v)].append(p)
        return sum(len(g)-1 for g in groups.values())
    collisions=count_collisions(zip(ps,new))
    boundary=[];offset=0
    for k,d in cs:
        n=1 if k in ('<line>','<arc>') else len(d['points'])-1
        ids=range(n) if k=='<polyline>' else [0]
        boundary.extend((ps[offset+i],new[offset+i]) for i in ids);offset+=n
    vertex_collisions=count_collisions(boundary)
    ds=copy.deepcopy(cs);it=iter(new)
    for k,d in ds:
        if k in ('<line>','<arc>'):d['points'][0]=next(it)
        else:d['points']=[next(it) for _ in d['points'][:-1]]+[None]
    records=[]
    for (k,d),(nk,nd) in zip(ds,ds[1:]+ds[:1]):
        a=d['points'][0];b=nd['points'][0]
        if k=='<line>':r={'type':'Line3D','start_point':pt(a),'end_point':pt(b)}
        elif k=='<arc>':
            old=cs[len(records)][1];x,y,o=old['points'];sign=-1 if old['orientation']=='CW' else 1
            ax,ay=x[0]-o[0],x[1]-o[1];bx,by=y[0]-o[0],y[1]-o[1]
            angle=sign*((sign*math.atan2(ax*by-ay*bx,ax*bx+ay*by))%(2*math.pi));sweep=q(angle,'angle')
            if 0<abs(sweep)<2*math.pi:bulge=math.tan(sweep/4)
            else:bulge=sign*q(abs(math.tan(angle/4)),'bulge')
            mid=[(a[0]+b[0])/2+(b[1]-a[1])*bulge/2,(a[1]+b[1])/2-(b[0]-a[0])*bulge/2]
            r={'type':'Arc3D','start_point':pt(a),'end_point':pt(b),'mid_point':pt(mid)}
        elif k=='<nurbs>':
            d['points'][-1]=b;r={'type':'NurbsCurve3D','degree':d['degree'],'control_points':[pt(p) for p in d['points']],'weights':d['weights'],'knots':d['knots'],'is_periodic':d['periodic']}
        else:
            d['points'][-1]=b;r={'type':'Polyline3D','points':[pt(p) for p in d['points']],'start_point':pt(a),'end_point':pt(b)}
        records.append(r)
    entry={'point_count':len(ps),'sum_error_mm':sum(errors),'max_error_mm':max(errors),'max_local_error_mm':max(relative),'distinct_vertex_collisions':vertex_collisions,'all_point_collisions':collisions,'coordinate_tokens':2*len(ps),'extra_tokens':{'A':0,'B':0,'C':0,'D':0}[mode]}
    try:entry.update(faces({'loops':[{'id':'loop_000001','is_outer':True,'orientation':ori if ori!='NoneLoopOrientation' else None,'profile_curves':records}],'properties':{}}))
    except Exception as e:entry.update(valid=False,closed=False,error=repr(e))
    return entry

def main():
    install_exact_knot_constructor();results=[]
    for row in json.load(open(OUT/'cohort.json')):
        if row['split']!='train':continue
        s=read_json(row['assets']['existing_bplus'])['supervision']
        loops=list(curves_at(s['command']['tokens']))
        diagnostic_points=[p for _,_,cs in loops for k,d in cs for p in (d['points'][:2] if k=='<arc>' else d['points'])]
        diagnostic_center=[(max(p[j] for p in diagnostic_points)+min(p[j] for p in diagnostic_points))/2 for j in range(2)] if diagnostic_points else [0.,0.]
        diagnostic_scale=max((abs(p[j]-diagnostic_center[j]) for p in diagnostic_points for j in range(2)),default=1.) or 1.
        for pos,ori,cs in loops:
            result={'record_key':row['record_key'],'identity':row['identity'],'position':pos,'approaches':{}}
            for mode in 'ABCD':
                try:result['approaches'][mode]=run_loop(cs,ori,mode,diagnostic_scale,diagnostic_center)
                except Exception as e:result['approaches'][mode]={'error':repr(e),'valid':False,'closed':False}
            results.append(result)
        (OUT/'coordinate-comparison-frozen-detail.json').write_text(json.dumps(results,indent=2))
        print(row['identity'][1],len(results),flush=True)
    summary={}
    for mode in 'ABCD':
        rs=[r['approaches'][mode] for r in results];n=sum(r.get('point_count',0) for r in rs)
        summary[mode]={'loops':len(rs),'points':n,'mae_mm':sum(r.get('sum_error_mm',0) for r in rs)/n,'max_physical_error_mm':max(r.get('max_error_mm',0) for r in rs),'max_local_accumulated_error_mm':max(r.get('max_local_error_mm',0) for r in rs),'collisions':sum(r.get('distinct_vertex_collisions',0) for r in rs),'all_point_collisions':sum(r.get('all_point_collisions',0) for r in rs),'closed':sum(r['closed'] for r in rs),'occ_valid_faces':sum(r['valid'] for r in rs),'coordinate_tokens':sum(r.get('coordinate_tokens',0) for r in rs),'extra_tokens':sum(r.get('extra_tokens',0) for r in rs)}
    summary['D']['extra_tokens']=4*len({r['record_key'] for r in results})
    summary['D']['overhead_note']='Estimated 3 BIN values (2D center, scale) plus marker per record; oracle diagnostic only, not serialized production tokens.'
    (OUT/'coordinate-comparison-frozen.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
