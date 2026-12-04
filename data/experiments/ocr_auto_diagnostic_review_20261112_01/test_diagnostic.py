import unittest
try:
    import diagnostic as d
except ModuleNotFoundError:
    d=None

class DiagnosticTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(d,'diagnostic module not implemented')
    def test_missing_gt_does_not_turn_output_into_false_positive_or_cer(self):
        self.assertIsNone(d.metrics(None,'invented'))
        self.assertIsNone(d.metrics('','invented')['cer'])
    def test_unicode_and_whitespace_normalization_preserves_display_input(self):
        text=' e\u0301\n x '
        self.assertEqual(d.normalize(text),'é x');self.assertEqual(text,' e\u0301\n x ')
    def test_error_counts_keep_omissions_and_insertions(self):
        self.assertEqual(d.metrics('abc','')['deletions'],3)
        self.assertEqual(d.metrics('abc','abcx')['insertions'],1)
    def test_new_han_script_is_suspicious_not_an_automatic_gt_edit(self):
        self.assertEqual(d.scripts('Position_ids'),{'latin'})
        self.assertIn('han',d.scripts('Position 记录')-d.scripts('Position_ids'))
    def test_disjoint_partial_detections_can_cover_gt_without_single_match(self):
        box=[0,0,10,10];detections=[{'bbox':[0,0,4,10]},{'bbox':[4,0,8,10]}]
        self.assertIsNone(d.best_match(box,detections))
        self.assertAlmostEqual(d.union_area([x['bbox'] for x in detections])/d.area(box),.8)
    def test_union_does_not_double_count_overlapping_boxes(self):
        self.assertEqual(d.union_area([[0,0,10,10],[5,0,15,10]]),150)
    def test_affine_bbox_mapping_uses_recorded_transform(self):
        self.assertEqual(d.transform_box([0,0,10,10],[{'matrix':[[1,0,5],[0,1,-2]]}]),[5,-2,15,8])
    def test_queue_is_unique_bounded_and_diverse(self):
        cases=[{'id':str(i),'dataset':ds,'page_id':str(i),'flags':{'A':['reason'],'B':['other']},'priority':i} for i,ds in enumerate(['mixed']*4+['fc_a']*4+['hdbpmn']*4)]
        queue=d.select_queue(cases,['A','B'],limit=6)
        self.assertEqual(len({c['id'] for c in queue}),len(queue))
        self.assertLessEqual(sum(c['review_type']=='A' for c in queue),6)
        self.assertLessEqual(sum(c['tier']==1 for c in queue),4)
        self.assertEqual({c['dataset'] for c in queue if c['review_type']=='A'},{'mixed','fc_a','hdbpmn'})
    def test_known_anchor_keeps_its_intended_review_category(self):
        case={'id':'known','dataset':'mixed','page_id':'p','flags':{'A':['r'],'B':['r']},'anchor':'B','priority':10}
        queue=d.select_queue([case],['A','B'])
        self.assertEqual(queue[0]['review_type'],'B')

if __name__=='__main__':unittest.main()
