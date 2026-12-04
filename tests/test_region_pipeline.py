import copy
import unittest
from src.evaluation.region_geometry import crop_plan,tile_plan,stitch,repetitive,validate_annotations


class RegionPipelineTests(unittest.TestCase):
    def test_duplicate_removal_requires_spatial_overlap(self):
        line='정상적으로 반복될 수도 있는 문장입니다.'
        a={'id':'a','bbox':[0,0,100,100],'order':0,'prediction':'첫 줄\n'+line}
        b={'id':'b','bbox':[0,90,100,190],'order':1,'prediction':line+'\n마지막 줄'}
        text,removed=stitch([b,a]);self.assertEqual(text.count(line),1);self.assertEqual(len(removed),1)
        b['bbox']=[0,110,100,210];text,removed=stitch([a,b]);self.assertEqual(text.count(line),2);self.assertEqual(removed,[])

    def test_tiles_cover_whole_image_even_without_layout(self):
        sample={'id':'test','width':3024,'height':4032}
        plan=tile_plan(sample,{'regions':[]},{'crop_max_pixels':1605632})
        boxes=[r['bbox'] for r in plan['regions']]
        self.assertEqual(boxes[0][1],0);self.assertEqual(boxes[-1][3],4032)
        for a,b in zip(boxes,boxes[1:]):self.assertGreater(a[3],b[1])
        self.assertTrue(all(b[0]==0 and b[2]==3024 for b in boxes))

    def test_missed_anchor_causes_safe_fallback(self):
        sample={'id':'test','width':1000,'height':1000}
        layout={'regions':[{'id':'r','bbox':[0,0,500,500],'score':.9,'order':0,'kind':'text'}]}
        protocol={'max_crops':10,'padding_fraction':.008,'minimum_anchor_coverage':.9,'crop_min_pixels':200704,'image_budget_per_page':4816896,'crop_max_pixels':1605632}
        ocr={'lines':[{'bbox':[100,100,200,200]},{'bbox':[800,800,900,900]}]}
        plan=crop_plan(sample,layout,ocr,protocol)
        self.assertEqual(plan['anchor_coverage'],.5);self.assertEqual(plan['policy'],'full_page')

    def test_model_suggestion_cannot_become_verified_ground_truth(self):
        inventory={'samples':[{'id':'x','sha256':'abc','width':100,'height':100}]}
        document={'version':1,'samples':[{'id':'x','image_sha256':'abc','status':'draft','regions':[{'id':'r','bbox':[0,0,90,90],'order':0,'include':True,'kind':'text','text':'','status':'draft'}]}]}
        validate_annotations(document,inventory)
        invalid=copy.deepcopy(document);invalid['samples'][0].update(status='verified',reviewer='Reviewer',human_confirmed=True)
        with self.assertRaises(ValueError):validate_annotations(invalid,inventory)
        valid=copy.deepcopy(invalid);valid['samples'][0]['regions'][0].update(status='verified',text='이미지에서 확인한 정답')
        validate_annotations(valid,inventory)
        invalid=copy.deepcopy(valid);invalid['samples'][0]['image_sha256']='changed'
        with self.assertRaises(ValueError):validate_annotations(invalid,inventory)

    def test_long_repetition_flag_without_deleting_valid_short_repeats(self):
        self.assertTrue(repetitive(('abcdefghijklmnopqrstuvwxyz0123456789'*4)*4))
        self.assertFalse(repetitive('토큰 0 → [2880]\n토큰 1 → [2880]\n토큰 2 → [2880]'))

    def test_alignment_suggestions_remain_separate_from_verified_text(self):
        from src.evaluation.region_reporting import suggestions
        reference='첫 번째 문단의 정답입니다.\n두 번째 문단의 정답입니다.'
        ocr={'lines':[{'text':'첫 번째 문단의 정답입니다.','bbox':[0,0,100,30]},
                      {'text':'두 번째 문단의 정답입니다.','bbox':[0,60,100,90]}]}
        regions=[{'id':'r','bbox':[0,0,100,40],'text':'','status':'draft'}]
        result=suggestions(reference,ocr,regions)
        self.assertEqual(result['r']['suggested_text'],'첫 번째 문단의 정답입니다.')
        self.assertEqual(regions[0]['text'],'')
        self.assertEqual(regions[0]['status'],'draft')

    def test_verified_test_regions_never_export_as_training_data(self):
        import tempfile,json
        from pathlib import Path
        from src.evaluation.region_pipeline import export_labels
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            root=Path(folder)
            (root/'inventory.json').write_text(json.dumps({'split_sha256':'split','samples':[{'id':'x','sha256':'abc','width':100,'height':100,'image':'image.png','split':'test'}]}))
            annotation={'version':1,'samples':[{'id':'x','image_sha256':'abc','status':'verified','reviewer':'QA fixture','human_confirmed':True,
                'regions':[{'id':'r','bbox':[0,0,90,90],'order':0,'include':True,'kind':'text','text':'QA fixture, not real training data','status':'verified'}]}]}
            path=root/'input.json';path.write_text(json.dumps(annotation));target=root/'dataset.json'
            export_labels(root,path,target);dataset=json.loads(target.read_text())
            self.assertEqual(dataset['train_regions'],[]);self.assertEqual(dataset['validation_regions'],[])
            self.assertEqual(len(dataset['diagnostic_test_regions']),1)
            annotation['samples'][0]['status']='draft';path.write_text(json.dumps(annotation))
            with self.assertRaises(ValueError):export_labels(root,path,root/'rejected.json')


if __name__=='__main__':unittest.main()
