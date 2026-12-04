import importlib.util,unittest
SPEC=importlib.util.find_spec('selection_scope')
if SPEC:from selection_scope import scope_flags
class ScopeTests(unittest.TestCase):
    def test_non_korean_error_in_mixed_source_does_not_mean_korean_escape(self):
        self.assertIsNotNone(SPEC,'language and mixed-source gates must be separate')
        p=dict(errors=739,korean_errors=239,exact=53);old=dict(errors=735,korean_errors=239,exact=54);new=dict(errors=736,korean_errors=239,exact=53)
        self.assertEqual(scope_flags(0,new,old,p),(True,False))
    def test_korean_escape_remains_disqualifying(self):
        self.assertIsNotNone(SPEC,'language gate missing');v=dict(errors=10,korean_errors=5,exact=2)
        self.assertEqual(scope_flags(1,v,v,v),(False,True))
if __name__=='__main__':unittest.main()
