import unittest
import cv2,numpy as np
try:import layout
except ModuleNotFoundError:layout=None


class LayoutTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(layout,'layout not implemented')
    def text(self):return np.full((110,260,3),255,np.uint8)
    def test_fraction_keeps_its_2d_layout(self):
        a=self.text();cv2.putText(a,'a+b',(85,35),0,.65,(0,0,0),2);cv2.line(a,(65,50),(220,50),(0,0,0),2);cv2.putText(a,'2c',(120,85),0,.7,(0,0,0),2)
        self.assertTrue(layout.math_guard(a)['protected'])
    def test_two_program_lines_are_not_a_fraction(self):
        a=self.text();cv2.putText(a,'i=0',(90,25),0,.7,(0,0,0),2);cv2.putText(a,'state=false',(10,85),0,.8,(0,0,0),2)
        self.assertFalse(layout.math_guard(a)['protected'])
    def test_whole_width_paper_rule_is_not_a_fraction_bar(self):
        a=self.text();cv2.line(a,(0,50),(259,50),(80,80,80),1)
        self.assertFalse(layout.math_guard(a)['protected'])
    def test_faint_grid_segment_between_dark_words_is_not_a_fraction(self):
        a=self.text();cv2.putText(a,'a+b',(85,35),0,.65,(0,0,0),2);cv2.line(a,(65,50),(220,50),(160,160,160),1);cv2.putText(a,'2c',(120,85),0,.7,(0,0,0),2)
        self.assertFalse(layout.math_guard(a)['protected'])
    def test_small_upper_note_is_split_from_lower_word_without_gt(self):
        a=np.full((55,290,3),255,np.uint8)
        cv2.putText(a,'send item',(2,42),0,.65,(0,0,0),1)
        cv2.putText(a,'by noon',(195,15),0,.32,(0,0,0),1)
        cv2.putText(a,'reply',(195,43),0,.65,(0,0,0),1)
        boxes=layout.refine_block(a,[180,0,290,53],main_height=35)
        self.assertGreaterEqual(len(boxes),2,boxes)
        self.assertTrue(any(b[3]<=25 for b in boxes),boxes)
        self.assertTrue(any(b[1]>=20 for b in boxes),boxes)
    def test_one_real_line_remains_one_block(self):
        a=self.text();cv2.putText(a,'one actual line',(5,65),0,.8,(0,0,0),2)
        self.assertEqual(layout.refine_block(a,[0,0,260,110],main_height=30),[[0,0,260,110]])
    def test_staggered_word_fragments_are_not_separate_rows(self):
        a=self.text()
        cv2.putText(a,'update',(2,65),0,.8,(0,0,0),2)
        cv2.putText(a,'weights',(120,76),0,.6,(0,0,0),2)
        self.assertEqual(layout.refine_block(a,[0,0,260,110],30),[[0,0,260,110]])
    def test_disjoint_x_fragments_with_overlapping_y_are_one_level(self):
        self.assertFalse(layout.separate_levels([[0,2,80,40],[90,15,160,43],[175,0,220,35]]))
    def test_overlapping_x_rows_are_separate_levels(self):
        self.assertTrue(layout.separate_levels([[100,2,200,14],[100,24,210,49]]))
    def test_duplicate_fragment_is_not_read_twice(self):
        a=np.full((70,220,3),255,np.uint8);cv2.putText(a,'abc xyz',(5,50),0,.8,(0,0,0),2)
        nodes=[{'bbox':[0,15,215,60],'score':.9},{'bbox':[95,20,210,60],'score':.7}]
        kept,removed=layout.deduplicate(a,nodes)
        self.assertEqual(len(kept),1);self.assertEqual(len(removed),1)


if __name__=='__main__':unittest.main()
