import unittest
try:import protocol as p
except ModuleNotFoundError:p=None

class ProtocolTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(p,'protocol not implemented')
    def test_only_literal_text_annotation_is_training_gt(self):
        anns=[dict(id=1,image_id=0,category='text',text='i=0',bbox=[1,2,10,8]),dict(id=2,image_id=0,category='process',text='ignored',bbox=[0,0,10,10]),dict(id=3,image_id=0,category='text',prediction='guessed',bbox=[0,0,10,10])]
        r=p.fc_regions(anns,0);self.assertEqual([(a['text'],a['bbox']) for a in r],[('i=0',[1,2,11,10]),(None,[0,0,10,10])])
    def test_id_namespace_is_scoped_by_selected_image(self):
        self.assertEqual(p.fc_regions([dict(id=1,image_id=2,category='text',text='wrong',bbox=[0,0,2,2])],0),[])
    def test_missing_native_word_annotation_is_not_fabricated(self):
        self.assertIsNone(p.unique_annotation([]))
        self.assertEqual(p.unique_annotation(['actual.xml']),'actual.xml')
        with self.assertRaises(ValueError):p.unique_annotation(['a.xml','b.xml'])
    def test_neighbor_full_text_in_crop_is_risky(self):
        self.assertTrue(p.overlaps_neighbor([0,0,30,20],[[20,0,40,20]]))
        self.assertFalse(p.overlaps_neighbor([0,0,15,20],[[20,0,40,20]]))
    def test_nonfinite_and_clipped_box_is_not_trainable(self):
        self.assertEqual(p.box_reason([-1,0,10,10],20,20),'outside_image')
        self.assertEqual(p.box_reason([0,0,float('nan'),10],20,20),'nonfinite_box')
    def test_loss_weights_balance_domains_without_repeating_data(self):
        w=p.domain_weights({'mixed':2,'fc_a':1,'hdbpmn':5})
        self.assertAlmostEqual(2*w['mixed']/8,.5);self.assertAlmostEqual(w['fc_a']/8,.25);self.assertAlmostEqual(5*w['hdbpmn']/8,.25)
    def test_public_gain_cannot_override_korean_regression(self):
        base={d:dict(errors=10,chars=1000,exact=20,korean_cer=0.1) for d in ['mixed','fc_a','hdbpmn']}
        good={d:dict(v) for d,v in base.items()};good['fc_a']['errors']=4
        bad={d:dict(v) for d,v in good.items()};bad['mixed']['errors']=11
        self.assertTrue(p.qualifies(base,good));self.assertFalse(p.qualifies(base,bad))
    def test_exact_match_regression_blocks_selection(self):
        a={d:dict(errors=10,chars=1000,exact=20,korean_cer=.1) for d in ['mixed','fc_a','hdbpmn']};b={d:dict(v) for d,v in a.items()};b['fc_a'].update(errors=1,exact=19)
        self.assertFalse(p.qualifies(a,b))
    def test_equal_metrics_do_not_count_as_improvement(self):
        a={d:dict(errors=10,chars=1000,exact=20,korean_cer=.1) for d in ['mixed','fc_a','hdbpmn']}
        self.assertFalse(p.qualifies(a,a))

if __name__=='__main__':unittest.main()
