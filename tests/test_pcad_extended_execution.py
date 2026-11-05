"""Small actual-kernel checks for paired pointers and direct NURBS references."""
import unittest
from pcad_extended.geometry import tagged as T
from pcad_extended.grammar import encode
from pcad_extended.runtime import State,execute,key_dict

PLANE={'tag':'<pd>','value':T('plane',origin=[0,0,0],normal=[0,0,1],x_axis=[1,0,0])}

def run(tree,state):
    payload,_=encode(tree)
    state,feature=execute(payload['value_ids'],{e['position']:e['key'] for e in payload['pointer_targets']},state)
    return state,payload,feature

class ExecutionTests(unittest.TestCase):
    def test_two_distance_chamfer_two_pairs(self):
        state,_,_=run(T('ss',plane=PLANE,direction='<zp>',origin=[-1,-1],rotation=0,scale=2,
            profiles=[T('sp',loops=[T('sl',curves=[T('ln',start=p) for p in ([0,0],[1,0],[1,1],[0,1])])])],references=[]),State())
        state,_,_=run(T('se',profiles=[key_dict(state.bank('PROFILE')[0])],combine=T('new'),start=T('base'),extents=T('one',first=T('dist',distance=1))),state)
        shape=state.context.bodies['body_000001'];pairs=[]
        for edge in state.bank('EDGE'):
            g=edge.geometry
            if g['type']!='Line3D' or abs(g['end_point']['z']-g['start_point']['z'])<.5:continue
            support=edge.kernel_entity.ancestors(shape,'Face').Faces()[0]
            face=next(f for f in state.bank('FACE') if f.kernel_entity.isSame(support))
            pairs.append(dict(edge=key_dict(edge),face=key_dict(face)))
            if len(pairs)==2:break
        self.assertEqual(len(pairs),2)
        state,payload,feature=run({'tag':'<sc>','value':T('td',distance_one=.1,distance_two=.2,pairs=pairs)},state)
        self.assertEqual([e['slot'] for e in payload['pointer_targets']],['EDGE','FACE','EDGE','FACE'])
        self.assertEqual(feature['chamfer_type'],'TwoDistancesChamferType')
        self.assertTrue(state.context.bodies['body_000002'].isValid())

    def test_degrees_one_through_seven_direct_reference(self):
        for degree in range(1,8):
            with self.subTest(degree=degree):
                geometry=T('nu',degree=degree,poles=[[i/degree,.1*(i%2),0] for i in range(degree+1)],
                    knots=dict(values=[0]*(degree+1)+[1]*(degree+1)),weights=T('uw'))
                state,payload,_=run(T('ss',plane=PLANE,direction='<zp>',origin=[0,0],rotation=0,scale=1,
                    profiles=[],references=[T('ref',geometry=geometry,roles=['<fi>'],projection=None)]),State())
                self.assertFalse(payload['pointer_targets'])
                self.assertEqual(state.context.references['reference_000001']['geometry']['degree'],degree)

if __name__=='__main__':unittest.main()
