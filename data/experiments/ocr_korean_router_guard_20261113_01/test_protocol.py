import unittest
import protocol
class ProtocolTests(unittest.TestCase):
    def test_hangul_and_mixed_are_positive_but_latin_and_formula_are_negative(self):
        for text,want in [('분류',1),('RoPE 계산',1),('ㄱ',1),('i=0',0),('Output sqrt(delta)',0),('Adagrad',0)]:self.assertEqual(protocol.korean_label(text),want)
    def test_fit_rejects_validation_and_unlabeled_input(self):
        for row in [dict(phase='test',text='한글'),dict(phase='validation',text='한글'),dict(phase='train',text=None)]:
            with self.assertRaises(ValueError):protocol.training_label(row)
    def test_guard_never_promotes_parent_to_english_adapter(self):
        self.assertEqual(protocol.protect('parent',0.,.2),'parent');self.assertEqual(protocol.protect('diagram',.8,.2),'parent');self.assertEqual(protocol.protect('diagram',.01,.2),'diagram')
    def test_uncertain_missing_guard_score_falls_back(self):self.assertEqual(protocol.protect('diagram',None,.2),'parent')
    def test_disabled_candidate_preserves_old_route(self):self.assertEqual(protocol.protect('diagram',.99,None),'diagram')
if __name__=='__main__':unittest.main()
