import pathlib,sys,unittest
from unittest.mock import patch
sys.path.insert(0,'/home/user/Desktop/RADU')
import radu_guard
class FallbackTests(unittest.TestCase):
    def test_disabled_guard_preserves_current_router_result_not_parent_only(self):
        baseline=('English expert text',dict(lines=[dict(text='English expert text',ocr_route='diagram',bbox=[1,2,3,4],confidence=None)],metadata=dict(route_counts=dict(parent=0,diagram=1))))
        with patch.object(radu_guard,'read',return_value=dict(enabled=False)),patch('src.cv.ocr_dual_route.recognize_routed',return_value=baseline),patch.object(radu_guard.subprocess,'run',side_effect=AssertionError('no extra subprocess for disabled guard')):
            result=radu_guard.recognize_guarded(None,'gpu:0')
        self.assertEqual(result,baseline);self.assertEqual(result[1]['metadata']['route_counts']['diagram'],1)
if __name__=='__main__':unittest.main()
