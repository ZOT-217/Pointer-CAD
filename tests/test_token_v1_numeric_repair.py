"""Focused mathematical contracts; real OCC checks live in bounded probe reports."""
import math
import pytest
from models.crs_pointercad.token_v1 import *

def test_roles_no_clipping_turns_and_small_radii():
    assert dequantize(quantize(1e-9,'positive'),'positive')==1e-9
    for role,v in [('length',2.97025),('direction',1.0000000000000002),('delta',1e-9)]:
        assert math.isfinite(dequantize(quantize(v,role),role))
    for role,v in [('length',4.01),('positive',.99e-9),('delta',8.01)]:
        with pytest.raises(ValueError,match='out of range'):quantize(v,role)
    for v in (0,60*2*math.pi,-60*2*math.pi,18.84955592153876,376.99,-16):
        w=Writer();w.angle(v);out,_=Reader(w.tokens,w.entities).decode()
        assert abs(float(out[0])-v)<=math.pi/512
        if abs(v)>2*math.pi:assert abs(float(out[0]))>2*math.pi

def test_delta_feedback_hole_coordinates_and_large_offsets():
    w=Writer();w.coordinate_state={}
    points=[[2.,-2.],[2.00000001,-2.],[2.00000001,-1.99999999],[2.,-1.99999999]]
    for p in points:w.point(p)
    r=Reader(w.tokens,w.entities);r.coordinate_state={};qs=[r.pointn() for p in points]
    shift=[a-b for a,b in zip(qs[0],points[0])]
    assert len({tuple(p) for p in qs})==4
    assert max(distance([a+s for a,s in zip(p,shift)],q) for p,q in zip(points,qs))<5e-10
    assert len(w.tokens)==2*len(points)

def test_normalized_knots_more_than_1024_distinct():
    n=2051;p=6
    # Strictly nonuniform normalized gaps, with a domain offset that previously
    # could erase tiny increments. More distinct values than the BIN vocabulary.
    gaps=[1+(i%7)/10 for i in range(n-p)]
    ks=[1e4]
    for g in gaps:ks.append(ks[-1]+g/100)
    knots=[ks[0]]*(p+1)+ks[1:-1]+[ks[-1]]*(p+1)
    d={'degree':p,'points':[[i*1e-6,math.sin(i)*1e-5] for i in range(n)],'knots':knots,'weights':[1.]*n,'periodic':False}
    w=Writer();w.nurbs(d);back=Reader(w.tokens,w.entities).nurbs(2)
    assert len(set(back['knots']))==len(set(knots))>1024
    assert list(Counter(back['knots']).values())==list(Counter(knots).values())
    assert back['knots'][0]==0 and back['knots'][-1]==1
    assert len(back['knots'])==n+p+1
    assert all(a<b for a,b in zip(sorted(set(back['knots'])),sorted(set(back['knots']))[1:]))

def test_near_full_arc_bulge_shared_endpoints():
    w=Writer();w.put('LOOP_DELTA');w.put('CounterclockwiseLoopOrientation');w.coordinate_state={}
    w.put('ARC_BULGE_I');w.point([0.,0.]);w.put('CCW');w.num(math.tan((2*math.pi-1e-4)/4),'bulge')
    w.put('LINE_I');w.point([1e-6,0.]);w.put('LOOP_END')
    atoms,_=Reader(w.tokens,w.entities).decode();r=Atoms(atoms,3);arc,line=r.curve(),r.curve()
    assert endpoints(arc)[1]==endpoints(line)[0] and endpoints(arc)[0]==endpoints(line)[1]
    assert distance(*endpoints(arc))>0

def test_source_reordering_preserves_clamped_nurbs_geometry():
    a=('<line>',{'points':[[0.,0.],[1.,0.]]})
    b=('<nurbs>',{'degree':2,'points':[[1.,1.],[1.,.5],[1.,0.]],'knots':[10,10,10,20,20,20],'weights':[1,2,1],'periodic':False})
    c=('<line>',{'points':[[1.,1.],[0.,0.]]})
    cs,order=ordered_loop([a,c,b],with_order=True)
    assert order==[(0,False),(2,True),(1,False)]
    assert cs[1][1]['points']==list(reversed(b[1]['points']))
    assert all(endpoints(x)[1]==endpoints(y)[0] for x,y in zip(cs,cs[1:]+cs[:1]))
