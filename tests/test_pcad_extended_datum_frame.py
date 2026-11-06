"""WorldDatum source validation in a per-record model coordinate frame."""
import unittest
from copy import deepcopy
import numpy as np
from cadquery2crs.crs.contexts import ValidationContext
from cadquery2crs.crs.geometry.selection import world_datum_geometry,geometry_equivalent,LENGTH_GRID
from pcad_extended.datum_frame import identity_transform,model_datum,source_geometry,validate_feature
from pcad_extended.runtime import State,Lowerer,HANDLERS,candidate_snapshot,key_dict
from pcad_extended.native import FrozenState
from pcad_extended.grammar import encode,parse,tokens_from_ids
from tests.test_pcad_extended_planes import sketch,FIELD
from tests.test_pcad_extended_execution import run

FRAME={'center':[.125,-.25,.004],'scale':44.44444444444444}

class DatumFrameTests(unittest.TestCase):
    def test_all_datums_transform_and_inverse(self):
        for name in ('XY','YZ','XZ'):
            with self.subTest(name=name):
                source=world_datum_geometry(name);model=model_datum(name,FRAME)
                np.testing.assert_allclose(list(model['origin'].values()),-FRAME['scale']*np.asarray(FRAME['center']),atol=LENGTH_GRID)
                for field in ('normal','x_axis','y_axis'):self.assertEqual(model[field],source[field])
                self.assertTrue(geometry_equivalent(source_geometry(model,FRAME),source))
                self.assertEqual(model_datum(name,identity_transform()),source)
                # Zero-centered scaling leaves the original datum unchanged.
                self.assertEqual(model_datum(name,{'center':[0,0,0],'scale':19.}),source)

    def test_frozen_live_geometry_and_frame_survive_commit(self):
        live=State(global_transform=deepcopy(FRAME))
        frozen=FrozenState({'step_index':0,'candidates':{}},{'sequence':[],'features':{}},{'global':deepcopy(FRAME)})
        self.assertEqual(candidate_snapshot(frozen),candidate_snapshot(live))
        for name in ('XY','YZ','XZ'):
            candidate=next(c for c in live.bank('FACE',FIELD) if c.key.owner==name)
            self.assertEqual(candidate.geometry,model_datum(name,FRAME))
            tree=sketch({'tag':'<pface>','value':key_dict(candidate)})
            tree['value']['direction']={'XY':'<zp>','YZ':'<xp>','XZ':'<yn>'}[name]
            result,_,feature=run(tree,live)
            self.assertEqual(result.global_transform,FRAME)
            use=feature['reference_plane']
            self.assertEqual(use['source'],{'type':'WorldDatum','name':name})
            self.assertEqual(result.context.selections[use['selection']]['geometry'],model_datum(name,FRAME))
            self.assertEqual(candidate_snapshot(result)[1],candidate_snapshot(live)[1])

    def test_original_validation_retained_and_bad_source_rejected(self):
        state=State(global_transform=deepcopy(FRAME));key=key_dict(state.bank('FACE',FIELD)[0])
        payload,_=encode(sketch({'tag':'<pface>','value':key}))
        tree,_=parse(tokens_from_ids(payload['value_ids']),{1:key},bind=state.bind)
        lower=Lowerer(state);feature={'name':'Sketch 1',**lower.action(tree)}
        selections=deepcopy(lower.selections);handler=HANDLERS['Sketch']
        before=deepcopy((feature,selections));upstream_hook=handler.validate.__globals__['validate_selection_use']
        # Upstream validator still rejects normalized geometry without the adapter.
        with self.assertRaisesRegex(Exception,'selection_source_mismatch'):
            handler.validate(feature,'$.action',ValidationContext(selections=selections))
        validate_feature(handler,feature,'$.action',ValidationContext(selections=selections),FRAME)
        self.assertEqual((feature,selections),before)
        self.assertIs(handler.validate.__globals__['validate_selection_use'],upstream_hook)
        # Wrong frame, corrupted offset, and forged identity all remain failures.
        with self.assertRaisesRegex(Exception,'selection_source_mismatch'):
            validate_feature(handler,feature,'$.action',ValidationContext(selections=selections),identity_transform())
        bad=deepcopy(selections);bad[feature['reference_plane']['selection']]['geometry']['origin']['z']+=.1
        with self.assertRaisesRegex(Exception,'selection_source_mismatch'):
            validate_feature(handler,feature,'$.action',ValidationContext(selections=bad),FRAME)
        bad_feature=deepcopy(feature);bad_feature['reference_plane']['source']['name']='YZ'
        with self.assertRaisesRegex(Exception,'selection_source_mismatch'):
            validate_feature(handler,bad_feature,'$.action',ValidationContext(selections=selections),FRAME)
        # An identity-frame caller remains unaffected after transformed calls.
        identity,_,f=run(sketch({'tag':'<pface>','value':key}),State())
        handler.validate(identity.features['sketch_000001'],'$.action',ValidationContext(selections=identity.context.selections))

if __name__=='__main__':unittest.main()
