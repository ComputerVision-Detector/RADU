import io,pathlib,sys,tempfile,types,unittest
from unittest.mock import patch
sys.path.insert(0,'/home/user/Desktop/RADU')
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from src.web.backend import app as api
from src.cv.ocr_engine import recognize
def image_bytes():
    b=io.BytesIO();Image.new('RGB',(20,12),'white').save(b,'PNG');return b.getvalue()
class BackendTests(unittest.TestCase):
    def test_new_engine_can_reach_analysis_without_changing_default(self):
        async def external_worker(image,result,engine,device,session_id,name):return dict(ocr=dict(engine=engine),device=device)
        with tempfile.TemporaryDirectory() as folder,patch.object(api,'OUT',pathlib.Path(folder)),patch.object(api,'_run_analysis_worker',external_worker),TestClient(api.app) as client:
            r=client.post('/api/analyze?ocr_engine=paddleocrvl16routed&device=gpu:0',content=image_bytes(),headers={'content-type':'image/png'})
            self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()['ocr']['engine'],'paddleocrvl16routed')
            r=client.post('/api/analyze',content=image_bytes(),headers={'content-type':'image/png'})
            self.assertEqual(r.json()['ocr']['engine'],'none')
    def test_new_engine_rejects_cpu_before_creating_session(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(api,'OUT',pathlib.Path(folder)),TestClient(api.app) as client:
            r=client.post('/api/analyze?ocr_engine=paddleocrvl16routed&device=cpu',content=image_bytes())
            self.assertEqual(r.status_code,400);self.assertIn('GPU',r.json()['detail']);self.assertEqual(list(pathlib.Path(folder).iterdir()),[])
    def test_new_engine_dispatches_pixels_and_routing_metadata(self):
        dependency=types.ModuleType('src.cv.ocr_dual_route')
        dependency.recognize_routed=lambda image,device:('routed '+str(int(image[0,0,0])),dict(lines=[],metadata=dict(device=device)))
        with patch.dict(sys.modules,{'src.cv.ocr_dual_route':dependency}):
            text,details=recognize(np.full((2,2,3),17,dtype=np.uint8),'paddleocrvl16routed','gpu:0')
        self.assertEqual(text,'routed 17');self.assertEqual(details['metadata']['device'],'gpu:0')
if __name__=='__main__':unittest.main()
