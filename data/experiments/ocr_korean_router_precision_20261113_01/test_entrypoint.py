import json,pathlib,subprocess,sys,tempfile,unittest,importlib.util
SPEC=importlib.util.find_spec('radu_guard')
if SPEC:import radu_guard
class EntryTests(unittest.TestCase):
    def test_default_delegates_current_without_loading_candidate(self):
        self.assertIsNotNone(SPEC,'comparison callable is missing')
        from unittest.mock import patch
        sys.path.insert(0,'/home/user/Desktop/RADU')
        expected=('English',dict(lines=[dict(ocr_route='diagram')]))
        with patch('src.cv.ocr_dual_route.recognize_routed',return_value=expected),patch.object(radu_guard.subprocess,'run',side_effect=AssertionError('default must not load guard')):
            self.assertEqual(radu_guard.recognize_comparison(None,'gpu:0'),expected)
    def test_invalid_mode_is_rejected(self):
        self.assertIsNotNone(SPEC,'comparison callable is missing')
        with self.assertRaises(ValueError):radu_guard.recognize_comparison(None,mode='unknown')
    def test_worker_resolves_project_from_other_working_directory(self):
        script=pathlib.Path(__file__).resolve().parent/'page_worker.py';self.assertTrue(script.exists(),'page worker is missing')
        with tempfile.TemporaryDirectory() as d:
            out=pathlib.Path(d)/'out.json';r=subprocess.run([sys.executable,str(script),'/missing-image.png','/missing-det.json',str(out),'--mode','new'],cwd=d,capture_output=True,text=True)
            self.assertEqual(r.returncode,1);self.assertTrue(out.exists());self.assertTrue(json.loads(out.read_text())['error'].startswith('FileNotFoundError'),json.loads(out.read_text()))
if __name__=='__main__':unittest.main()
