import json,pathlib,subprocess,sys,tempfile,unittest
class EntryPointTests(unittest.TestCase):
    def test_worker_resolves_project_package_from_an_unrelated_cwd(self):
        script=pathlib.Path(__file__).resolve().parent/'page_worker.py'
        with tempfile.TemporaryDirectory() as d:
            out=pathlib.Path(d)/'out.json'
            r=subprocess.run([sys.executable,str(script),'/not-existing-image.png','/not-existing-detections.json',str(out),'--diagnostic'],cwd=d,capture_output=True,text=True)
            self.assertEqual(r.returncode,1);self.assertTrue(out.exists());self.assertTrue(json.loads(out.read_text())['error'].startswith('FileNotFoundError'),json.loads(out.read_text()))
if __name__=='__main__':unittest.main()
