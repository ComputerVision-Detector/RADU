import unittest
import numpy as np
try:import router as r
except ModuleNotFoundError:r=None
class RouterTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(r,'router not implemented')
    def test_feature_shape_is_fixed_and_finite_for_different_crops(self):
        a=r.features(np.full((20,80,3),255,np.uint8));b=r.features(np.zeros((90,35,3),np.uint8))
        self.assertEqual(a.shape,b.shape);self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all());self.assertGreater(len(a),500)
    def test_features_use_rgb_not_metadata(self):
        im=np.full((20,80,3),255,np.uint8)
        with self.assertRaises((TypeError,ValueError)):r.features(dict(rgb=im,text='answer',dataset='fc_a'))
        self.assertTrue(np.array_equal(r.features(im),r.features(im.copy())))
    def test_low_confidence_and_wide_regions_fall_back(self):
        self.assertEqual(r.choose(.74,2,dict(threshold=.75,max_aspect=12)),'parent')
        self.assertEqual(r.choose(.99,13,dict(threshold=.75,max_aspect=12)),'parent')
        self.assertEqual(r.choose(.99,2,dict(threshold=.75,max_aspect=12)),'diagram')
    def test_hangul_presence_suspicion_forces_parent_without_reading_gt(self):
        self.assertEqual(r.choose(.9999,2,dict(threshold=.5,max_aspect=None,max_hangul=.05),hangul_score=.8),'parent')
        self.assertEqual(r.choose(.9999,2,dict(threshold=.5,max_aspect=None,max_hangul=.05),hangul_score=.01),'diagram')
    def test_nonfinite_score_is_rejected(self):
        with self.assertRaises(ValueError):r.choose(float('nan'),2,dict(threshold=.5,max_aspect=None))
    def test_runtime_rejects_gt_and_domain_fields(self):
        self.assertTrue(r.validate_jobs([dict(id='x',image='crop.png',crop_sha256='h')]))
        with self.assertRaises(ValueError):r.validate_jobs([dict(id='x',image='crop.png',crop_sha256='h',reference='answer')])
    def test_group_plan_restores_original_order(self):
        choices=['diagram','parent','diagram','parent'];groups=r.group_plan(choices)
        self.assertEqual(groups,[('parent',[1,3]),('diagram',[0,2])])
        self.assertEqual(r.restore([(i,str(i)) for _,indices in groups for i in indices],4),['0','1','2','3'])
    def test_paired_modes_keep_independent_adapter_state(self):
        class Engine:
            active='parent'
            def activate(self,name):self.active=name
        engine=Engine();states=r.ModeStates()
        states.enter('router',engine);engine.activate('diagram');states.leave('router',engine)
        states.enter('parent',engine);self.assertEqual(engine.active,'parent');states.leave('parent',engine)
        states.enter('router',engine);self.assertEqual(engine.active,'diagram')
    def test_restore_rejects_missing_or_duplicate_results(self):
        with self.assertRaises(ValueError):r.restore([(0,'a'),(0,'b')],2)
    def test_numpy_probability_matches_exported_logistic(self):
        artifact=dict(mean=[1.,2.],scale=[2.,1.],coef=[.3,-.5],intercept=.2)
        self.assertAlmostEqual(r.probability(np.array([3.,1.]),artifact),1/(1+np.exp(-1.)))
if __name__=='__main__':unittest.main()
