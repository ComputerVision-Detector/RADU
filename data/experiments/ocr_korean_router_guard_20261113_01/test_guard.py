import unittest
import numpy as np
from guard_net import tiles,aggregate
class GuardTests(unittest.TestCase):
    def test_tiling_keeps_the_end_of_a_long_bbox(self):
        a=np.full((64,700,3),255,dtype=np.uint8);a[:,-10:]=0;t=tiles(a)
        self.assertEqual(t.shape[1:],(1,64,256));self.assertGreater(t[-1].sum(),0)
    def test_blank_and_small_inputs_produce_finite_fixed_tiles(self):
        t=tiles(np.full((7,31,3),255,dtype=np.uint8));self.assertTrue(np.isfinite(t).all());self.assertEqual(t.dtype,np.uint8)
    def test_overflow_is_unknown_not_negative(self):self.assertIsNone(tiles(np.zeros((1,10000,3),dtype=np.uint8)))
    def test_non_rgb_is_rejected(self):
        with self.assertRaises(ValueError):tiles(np.zeros((3,4),dtype=np.uint8))
    def test_mil_uses_any_positive_tile_without_changing_bbox_order(self):
        self.assertEqual(aggregate([-.2,2.,-1.,-3.],[2,2]),[2.,-1.])
    def test_mil_rejects_missing_tile_outputs(self):
        with self.assertRaises(ValueError):aggregate([1.],[2])
if __name__=='__main__':unittest.main()
