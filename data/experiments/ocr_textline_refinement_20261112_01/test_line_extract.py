import unittest
import cv2
import numpy as np
try:
    import line_extract as x
except ModuleNotFoundError:
    x=None


class TextLineTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(x,'line_extract not implemented')
    def test_short_real_i_equals_zero_is_not_rejected_as_small_noise(self):
        a=np.full((45,110,3),255,np.uint8);cv2.putText(a,'i=0',(8,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
        support=x.support(a,[3,5,80,38],main_height=30)
        self.assertTrue(support['text_like'],support)
    def test_repeated_tiny_round_dots_are_not_a_text_row(self):
        a=np.full((45,110,3),255,np.uint8)
        for px in range(10,100,12):cv2.circle(a,(px,20),1,(0,0,0),-1)
        self.assertFalse(x.support(a,[3,12,107,28],main_height=30)['text_like'])
    def test_whitespace_is_not_a_text_row(self):
        a=np.full((45,110,3),255,np.uint8)
        self.assertFalse(x.support(a,[0,0,110,45],main_height=30)['text_like'])
    def test_single_row_fragments_keep_the_original_input(self):
        self.assertEqual(x.row_count([[0,10,80,35],[95,12,160,36]]),1)
    def test_small_upper_note_and_lower_main_are_distinct_levels(self):
        self.assertEqual(x.row_count([[0,14,165,43],[190,1,275,16],[190,24,275,44]]),2)
    def test_xy_order_preserves_left_then_upper_and_lower_right(self):
        b=[[190,24,275,44],[0,14,165,43],[190,1,275,16]]
        self.assertEqual(x.order_boxes(b),[1,2,0])
    def test_centered_top_line_precedes_full_width_bottom_line(self):
        self.assertEqual(x.order_boxes([[0,35,240,85],[100,1,150,28]]),[1,0])
    def test_clipping_never_produces_an_outside_or_empty_crop(self):
        self.assertEqual(x.clip_box([-5,-3,30,25],20,15),[0,0,20,15])
        self.assertIsNone(x.clip_box([25,30,35,40],20,15))


if __name__=='__main__':unittest.main()
