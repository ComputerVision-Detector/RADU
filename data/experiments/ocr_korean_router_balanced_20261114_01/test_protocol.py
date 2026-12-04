import importlib.util,unittest
SPEC=importlib.util.find_spec('protocol')
if SPEC:import protocol
class ProtocolTests(unittest.TestCase):
    def require(self):self.assertIsNotNone(SPEC,'balanced training protocol missing')
    def test_korean_overrides_embedded_math_and_latin(self):
        self.require();self.assertEqual(protocol.stratum('손실 L=x+y'),'korean')
    def test_english_symbol_and_code_are_separate(self):
        self.require()
        for text,want in [('Receive request','english_text'),('Output (-b-sqrt(delta))/2a','math_code'),('i=0','math_code'),('return value','math_code'),('123','math_code'),('∑','math_code')]:self.assertEqual(protocol.stratum(text),want)
    def test_weight_rejects_heldout_and_missing_gt(self):
        self.require()
        for row in [dict(phase='test',text='한글'),dict(phase='validation',text='x=1'),dict(phase='train',text=None)]:
            with self.assertRaises(ValueError):protocol.example_weight(row,.5,.1)
    def test_training_mass_is_fifty_twentyfive_twentyfive(self):
        self.require()
        groups=['korean','korean','english_text','english_text','english_text','math_code'];w,pw=protocol.balance_weights(groups,[3.,1.,4.,1.,1.,4.])
        masses={g:sum(z*(pw if g=='korean' else 1) for g2,z in zip(groups,w) if g2==g) for g in set(groups)}
        self.assertAlmostEqual(masses['korean'],2*masses['english_text']);self.assertAlmostEqual(masses['english_text'],masses['math_code'])
    def test_missing_stratum_cannot_silently_change_balance(self):
        self.require()
        with self.assertRaises(ValueError):protocol.balance_weights(['korean','english_text'],[1.,1.])
    def test_selector_preserves_korean_and_english_before_math_optimization(self):
        self.require();a=dict(eligible=False,korean_ok=True,english_ok=True,escaped=0,math_false_protection=1,false_protection=20,rank=.2,protected=22);b=dict(a,english_ok=False,math_false_protection=0,false_protection=100)
        self.assertIs(protocol.pick([b,a]),a)
    def test_selector_prioritizes_math_in_comparable_candidates(self):
        self.require();a=dict(eligible=True,korean_ok=True,english_ok=True,escaped=0,math_false_protection=1,false_protection=20,rank=.2,protected=22);b=dict(a,math_false_protection=2,false_protection=10)
        self.assertIs(protocol.pick([b,a]),a)
    def test_unknown_guard_is_conservative_and_never_promotes_parent(self):
        self.require();self.assertEqual(protocol.protect('diagram',None,.1),'parent');self.assertEqual(protocol.protect('parent',0.,.1),'parent');self.assertEqual(protocol.protect('diagram',1.,None),'diagram')
if __name__=='__main__':unittest.main()
