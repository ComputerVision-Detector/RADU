import unittest
import numpy as np
try:
    import multiline as m
except ModuleNotFoundError:
    m=None


class MultilineTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(m,'multiline not implemented')
    def test_blank_and_single_row_remain_whole(self):
        a=np.full((60,180,3),255,np.uint8)
        self.assertEqual(m.plan(a)['bounds'],[0,60])
        for x in [12,32,52,72,92]:a[20:40,x:x+9]=0
        self.assertEqual(m.plan(a)['bounds'],[0,60])
    def test_two_rows_split_in_empty_space_and_preserve_every_pixel(self):
        a=np.full((100,240,3),255,np.uint8)
        for y in [12,65]:
            for x in [20,43,66,89,112,135]:a[y:y+18,x:x+10]=0
        p=m.plan(a);self.assertEqual(len(p['bounds']),3)
        cut=p['bounds'][1];self.assertTrue(30<=cut<=65)
        parts=m.strips(a,p['bounds'])
        self.assertTrue(np.array_equal(np.concatenate(parts,axis=0),a))
    def test_a_fraction_bar_does_not_turn_into_two_text_rows(self):
        a=np.full((100,180,3),255,np.uint8)
        for y in [10,65]:
            for x in [55,75,95]:a[y:y+15,x:x+8]=0
        a[48:51,35:145]=0
        self.assertEqual(m.plan(a)['bounds'],[0,100])
    def test_small_noise_in_blank_gap_cannot_be_silently_deleted(self):
        a=np.full((100,240,3),255,np.uint8)
        for y in [12,65]:
            for x in [20,43,66,89,112,135]:a[y:y+18,x:x+10]=0
        a[48,200]=0;p=m.plan(a)
        self.assertTrue(np.array_equal(np.concatenate(m.strips(a,p['bounds']),axis=0),a))
    def test_packing_keeps_top_row_before_bottom_without_resizing(self):
        a=np.zeros((10,20,3),np.uint8);b=np.full((6,20,3),100,np.uint8)
        out=m.pack([a,b],gap=5,background=[255,255,255])
        self.assertEqual(out.shape,(10,45,3));self.assertTrue(np.array_equal(out[:,:20],a))
        self.assertTrue(np.array_equal(out[2:8,25:45],b))
    def test_reference_absence_is_na_and_partial_gt_does_not_score(self):
        self.assertEqual(m.scope([0,0,50,30],[{'bbox':[0,0,100,30],'text':'whole'}]),'partial_gt')
        self.assertEqual(m.scope([0,0,50,30],[]),'unmatched')
        self.assertEqual(m.scope([0,0,50,30],[{'bbox':[0,0,50,30],'text':'whole'}]),'complete_single_gt')
    def test_presence_counts_duplicates_and_excludes_substrings(self):
        self.assertEqual(m.word_presence(['in','in','time'],'until in time'),(2,3))
        self.assertEqual(m.word_presence(['in'],'until'),(0,1))


if __name__=='__main__':unittest.main()
