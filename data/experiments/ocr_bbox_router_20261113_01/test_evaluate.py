import unittest,json,tempfile,pathlib
import evaluate as e
class EvaluationTests(unittest.TestCase):
    def test_fresh_routed_diagram_output_enters_expert_cache(self):
        old=e.ROOT
        try:
            with tempfile.TemporaryDirectory() as folder:
                e.ROOT=pathlib.Path(folder)
                (e.ROOT/'test-cache.json').write_text(json.dumps(dict(parent={'h':dict(text='A')},diagram={})))
                (e.ROOT/'test-benchmark-predictions.jsonl').write_text(json.dumps(dict(expert='diagram',crop_sha256='h',text='B'))+'\n')
                c=e.cache('test');self.assertEqual(c['diagram']['h']['text'],'B')
        finally:e.ROOT=old
    def test_raw_cache_conflict_is_not_silently_overwritten(self):
        old=e.ROOT
        try:
            with tempfile.TemporaryDirectory() as folder:
                e.ROOT=pathlib.Path(folder)
                (e.ROOT/'test-cache.json').write_text(json.dumps(dict(parent={'h':dict(text='A')},diagram={})))
                (e.ROOT/'test-counterfactual-predictions.jsonl').write_text(json.dumps(dict(expert='parent',crop_sha256='h',text='changed'))+'\n')
                with self.assertRaises(AssertionError):e.cache('test')
        finally:e.ROOT=old
if __name__=='__main__':unittest.main()
