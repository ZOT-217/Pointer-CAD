"""Field-only plane views and unchanged shared head; no external assets."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from pcad_extended.grammar import encode,parse,tokens_from_ids,bank_name,pointer_selections,TOKEN_ID,VOCABULARY
from pcad_extended.geometry import tagged as T
from pcad_extended.runtime import State,execute,key_dict,candidate_snapshot
from pcad_extended.native import FrozenState
from pcad_extended.model import PCADModel,GeometryEncoder,key_string
from tests.test_pcad_extended_execution import run,PLANE
from tests.test_pcad_extended_feedback import Backbone

FIELD=('<ss>','plane')
def sketch(plane=PLANE,refs=None):
    return T('ss',plane=plane,direction='<zp>',origin=[0,0],rotation=0,scale=1,profiles=[],references=refs or [])

class PlaneTests(unittest.TestCase):
    def test_datum_identity_and_face_field_isolation(self):
        state=State();bank=state.bank('FACE',FIELD)
        self.assertEqual([c.key.owner for c in bank],['XY','YZ','XZ'])
        self.assertEqual(state.bank('FACE'),())
        self.assertEqual(state.bank('FACE',('<sh>','faces',0)),())
        self.assertEqual(state.bank('FACE',('<sc>','<td>','pairs',0,'face')),())
        datum=key_dict(bank[0])
        tree=sketch({'tag':'<pface>','value':datum})
        state,payload,feature=run(tree,state)
        self.assertEqual(feature['reference_plane']['source'],{'type':'WorldDatum','name':'XY'})
        self.assertEqual(payload['pointer_targets'][0]['key']['kind'],'WORLD_DATUM')
        with self.assertRaisesRegex(ValueError,'typed_pointer_.*mismatch'):
            encode(T('sh',bodies=[],faces=[datum],inside=.1,outside=0,style='<sharp>'))
        with self.assertRaises(ValueError):state.bind('FACE',datum,('<sh>','faces',0))
        # A regular B-Rep FACE remains eligible and keeps its own identity.
        cube,_,_=run(T('ss',plane=PLANE,direction='<zp>',origin=[0,0],rotation=0,scale=1,
            profiles=[T('sp',loops=[T('sl',curves=[T('ln',start=p) for p in ([0,0],[1,0],[1,1],[0,1])])])],references=[]),State())
        cube,_,_=run(T('se',profiles=[key_dict(cube.bank('PROFILE')[0])],combine=T('new'),start=T('base'),extents=T('one',first=T('dist',distance=.5))),cube)
        face=next(c for c in cube.bank('FACE',FIELD) if c.key.kind.value=='FACE' and abs(c.geometry.get('normal',{}).get('z',0))>.5)
        _,_,f=run(sketch({'tag':'<pface>','value':key_dict(face)}),cube)
        self.assertEqual(f['reference_plane']['source']['type'],'Body')
        self.assertTrue(all(c.key.kind.value=='FACE' for c in cube.bank('FACE')))

    def test_plane_reference_role_geometry_and_commit(self):
        refs=[T('cref',geometry=PLANE,roles=['<fi>'],projection=None),
              T('cref',geometry=PLANE,roles=['<con>'],projection=None),
              T('cref',geometry=T('caxis',origin=[0,0,0],direction=[0,0,1]),roles=['<fi>'],projection=None)]
        before=State();state,payload,_=run(sketch(refs=refs),before)
        candidates=state.bank('SKETCH_REFERENCE',FIELD)
        self.assertEqual([c.key.owner for c in candidates],['reference_000001'])
        self.assertEqual(before.bank('SKETCH_REFERENCE',FIELD),())
        _,_,f=run(sketch({'tag':'<pref>','value':key_dict(candidates[0])}),state)
        self.assertEqual(f['reference_plane']['source'],{'type':'SketchReference','reference':'reference_000001'})
        self.assertEqual(state.context.references['reference_000003']['geometry']['type'],'Line3D')
        tokens=tokens_from_ids(payload['value_ids'])
        self.assertEqual(tokens[-3:],['<end>','<end>','<es>'])
        self.assertEqual(len(payload['vector_substeps']),3)
        self.assertNotIn('NA',VOCABULARY)
        self.assertTrue(all(v=='NA' for v in payload['pointer_values']))
        with self.assertRaises(ValueError):parse(tokens[:-3]+tokens[-2:],{})

    def test_frozen_and_live_views_match(self):
        refs=[T('cref',geometry=PLANE,roles=['<fi>'],projection=None)]
        live,_,_=run(sketch(refs=refs),State())
        doc={'features':live.features,'sequence':live.sequence}
        raw={'step_index':1,'candidates':{'SKETCH_REFERENCE':[dict(key=key_dict(c),geometry=dict(c.geometry),metadata={}) for c in live.bank('SKETCH_REFERENCE')]}}
        frozen=FrozenState(raw,doc,{'global':{'center':[0,0,0],'scale':1}})
        self.assertEqual(candidate_snapshot(frozen),candidate_snapshot(live))

    def test_shifted_datum_guard_and_unsupported_extents(self):
        from pcad_extended.encoder import Encoder
        from cadquery2crs.crs.geometry.selection import world_datum_geometry
        from pcad_extended.datum_frame import model_datum
        transform={'center':[.2,.3,.4],'scale':2.}
        datum=model_datum('XY',transform)
        doc={'selections':{'s':{'geometry':datum}}};encoder=Encoder(doc,{'global':transform},{})
        use={'selection':'s','source':{'type':'WorldDatum','name':'XY'}}
        self.assertEqual(encoder.reference(use,'$.features.sketch_000001.reference_plane','PLANE')['tag'],'<pface>')
        datum['origin']['z']+=.25
        with self.assertRaisesRegex(ValueError,'WorldDatum_geometry_mismatch'):
            encoder.reference(use,'$.features.sketch_000001.reference_plane','PLANE')
        with self.assertRaisesRegex(ValueError,'unsupported_variant:ToEntityExtentDefinition'):
            encoder.side({'type':'ToEntityExtentDefinition'},'$.extent')
        from pcad_extended.grammar import REGISTRY
        self.assertNotIn('<to>',REGISTRY['ExtrudeSide'][1])
        self.assertNotIn('<to>',REGISTRY['RevolveSide'][1])
        self.assertNotIn('<from>',REGISTRY['Start'][1])

    def test_training_and_free_generation_use_same_plane_view(self):
        snapshot_banks,parameters=candidate_snapshot(State(global_transform={'center':[.2,-.3,.4],'scale':2.}));keys=snapshot_banks[bank_name('FACE',FIELD)]
        features=GeometryEncoder().eval()('.',dict(owners=[],profiles={},references={},parameter_candidates=parameters,step_index=0))
        for key in keys:
            self.assertEqual(features[key_string(key)].shape,(128,))
            self.assertTrue(torch.isfinite(features[key_string(key)]).all())
        class Geometry(nn.Module):
            def forward(self,*args):return features
        model=PCADModel(Backbone());model.geometry=Geometry();inputs={'input_ids':torch.tensor([[0]])}
        payload,_=encode(sketch({'tag':'<pface>','value':keys[0]}));payload['operation']='Sketch'
        snapshot={'candidate_banks':snapshot_banks};seen=[]
        def forward(backbone,embeddings,*args):return SimpleNamespace(last_hidden_state=embeddings)
        def score(h,bank):
            seen.append(bank.detach().clone());return torch.arange(len(bank),0,-1,dtype=bank.dtype)
        with patch('models.crs_pointercad.backbone_qwen35.position_ids',return_value=None),patch('models.crs_pointercad.backbone_qwen35.language_forward',side_effect=forward),patch.object(model,'score',side_effect=score):
            loss,details=model.action_loss(inputs,payload,snapshot,'.',return_details=True)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            expected=model.value_embedding.weight[TOKEN_ID['<pface>']]+model.feedback(features[key_string(keys[0])])
            torch.testing.assert_close(details['inputs'][2],expected)
            plan=iter(payload['value_ids']);model.eval()
            class Head(nn.Module):
                def __init__(self):super().__init__();self.weight=nn.Parameter(torch.zeros(1))
                def forward(self,h):
                    logits=torch.full((len(VOCABULARY),),-100.);logits[next(plan)]=100.;return logits
            model.value_head=Head();ids,lane,_=model.generate(inputs,snapshot,'.')
        self.assertEqual(pointer_selections(ids,lane)[1],keys[0])
        self.assertEqual(len(seen),2);torch.testing.assert_close(seen[0],seen[1])
        self.assertEqual(seen[0].shape,(3,128))

if __name__=='__main__':unittest.main()
