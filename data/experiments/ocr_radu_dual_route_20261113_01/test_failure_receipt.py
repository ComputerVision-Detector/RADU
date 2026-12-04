import json,pathlib,sys,tempfile,types,unittest
from unittest.mock import patch
sys.path.insert(0,'/home/user/Desktop/RADU')
import worker
class FailureReceiptTests(unittest.TestCase):
    def test_third_failing_bbox_is_journaled_before_fatal_stop(self):
        e=worker.Engine.__new__(worker.Engine);e.failures=2;e.calls=0;e.c=dict(device='cuda:0');e.proc=None;e.active='diagram'
        e.torch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda:None))
        e.model=types.SimpleNamespace(eval=lambda:None,requires_grad_=lambda value:None)
        with tempfile.TemporaryDirectory() as d,patch.object(worker,'ROOT',pathlib.Path(d)),patch.object(worker,'seeded',lambda:None),patch('src.training.ocr_vl_lora.encode',side_effect=ValueError('invalid crop')):
            with self.assertRaises(RuntimeError):e.one(dict(id='third-bbox',image='/not-read.png',crop_sha256='abc'))
            p=pathlib.Path(d)/'inference-failures.jsonl';self.assertTrue(p.exists(),'fatal bbox must be preserved')
            receipt=json.loads(p.read_text());self.assertEqual(receipt['id'],'third-bbox');self.assertIn('invalid crop',receipt['error'])
if __name__=='__main__':unittest.main()
