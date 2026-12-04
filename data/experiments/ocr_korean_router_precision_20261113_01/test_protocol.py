import importlib.util,unittest
SPEC=importlib.util.find_spec('protocol')
if SPEC:import protocol
class ProtocolTests(unittest.TestCase):
    def require(self):self.assertIsNotNone(SPEC,'new training/selection protocol is missing')
    def test_train_weight_rejects_heldout_and_missing_transcription(self):
        self.require()
        for r in [dict(phase='test',text='한글'),dict(phase='validation',text='hi'),dict(phase='train',text=None)]:
            with self.assertRaises(ValueError):protocol.example_weight(r,.1,.001)
    def test_hard_negative_and_short_positive_get_extra_weight(self):
        self.require()
        self.assertEqual(protocol.example_weight(dict(phase='train',text='sqrt(a)'),.01,.001),(0,4.))
        self.assertEqual(protocol.example_weight(dict(phase='train',text='English'),0.,.001),(0,1.))
        self.assertEqual(protocol.example_weight(dict(phase='train',text='10 강'),.9,.001),(1,3.))
    def test_unknown_is_conservative_and_parent_is_never_promoted(self):
        self.require();self.assertEqual(protocol.protect('diagram',None,.1),'parent');self.assertEqual(protocol.protect('parent',0.,.1),'parent');self.assertEqual(protocol.protect('diagram',0.,None),'diagram')
    def test_selection_prioritizes_korean_protection_before_false_positives(self):
        self.require()
        a=dict(eligible=False,korean_ok=True,escaped=0,false_protection=8,rank=.2,protected=10)
        b=dict(eligible=False,korean_ok=False,escaped=1,false_protection=0,rank=.1,protected=1)
        self.assertIs(protocol.pick([b,a]),a)
    def test_eligible_choice_minimizes_false_protection(self):
        self.require()
        a=dict(eligible=True,korean_ok=True,escaped=0,false_protection=5,rank=.2,protected=10)
        b=dict(eligible=True,korean_ok=True,escaped=0,false_protection=6,rank=.1,protected=8)
        self.assertIs(protocol.pick([b,a]),a)
if __name__=='__main__':unittest.main()
