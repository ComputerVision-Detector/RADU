"""Consumer-visible bbox/output contracts; no simulated OCR quality."""
import importlib.util,pathlib,unittest
P=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dual_worker',P/'integration/ocr_dual_route_worker.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class ContractTests(unittest.TestCase):
    def setUp(self):
        self.regions=[dict(region_id='det-0000',bbox=[1,2,8,9],crop_sha256='abc'),dict(region_id='det-0001',bbox=[2,10,9,18],crop_sha256='def')]
        self.pred=[dict(id='det-0000',crop_sha256='abc',text='한글',expert='parent',score=.02,error=None,limit=False),dict(id='det-0001',crop_sha256='def',text='i=0',expert='diagram',score=.99,error=None,limit=True)]
    def test_preserves_boxes_text_and_order_without_fake_ocr_confidence(self):
        lines,limits,counts=module.merge_outputs(self.regions,self.pred)
        self.assertEqual([r['text'] for r in lines],['한글','i=0']);self.assertEqual(lines[0]['bbox'],[1,2,8,9]);self.assertIsNone(lines[1]['confidence'])
        self.assertEqual(limits,['det-0001']);self.assertEqual(counts,dict(parent=1,diagram=1))
    def test_rejects_permuted_or_missing_bbox_results(self):
        for output in [self.pred[::-1],self.pred[:1]]:
            with self.assertRaises(ValueError):module.merge_outputs(self.regions,output)
    def test_rejects_crop_drift_instead_of_attaching_other_bbox_text(self):
        self.pred[0]['crop_sha256']='changed'
        with self.assertRaises(ValueError):module.merge_outputs(self.regions,self.pred)
    def test_propagates_failed_bbox_instead_of_silent_empty_success(self):
        self.pred[0]['error']='OOM'
        with self.assertRaises(RuntimeError):module.merge_outputs(self.regions,self.pred)
    def test_rejects_unverified_third_expert(self):
        self.pred[0]['expert']='formula'
        with self.assertRaises(ValueError):module.merge_outputs(self.regions,self.pred)
    def test_empty_detection_is_valid_and_preserves_empty_result(self):
        self.assertEqual(module.merge_outputs([],[]),([],[],dict(parent=0,diagram=0)))
if __name__=='__main__':unittest.main()
