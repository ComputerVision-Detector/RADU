import importlib.util,unittest
SPEC=importlib.util.find_spec('guard_net')
if SPEC:import guard_net
class GuardTests(unittest.TestCase):
    def require(self):self.assertIsNotNone(SPEC,'spatial-context guard is missing')
    def test_convolution_warmstart_preserves_old_logit_with_zero_context(self):
        self.require()
        import torch
        old=guard_net.previous_model();new=guard_net.model();new.warmstart(old.state_dict());old.eval();new.eval()
        x=torch.ones(2,1,64,256)
        with torch.inference_mode():self.assertTrue(torch.equal(old(x),new(x)))
    def test_context_features_add_trainable_spatial_information(self):
        self.require();net=guard_net.model()
        self.assertEqual(tuple(net.context.weight.shape),(1,1024));self.assertTrue(net.context.weight.requires_grad)
    def test_tiling_keeps_end_and_overflow_remains_unknown(self):
        self.require()
        import numpy as np
        a=np.full((64,700,3),255,dtype=np.uint8);a[:,-10:]=0
        self.assertGreater(guard_net.tiles(a)[-1].sum(),0)
        self.assertIsNone(guard_net.tiles(np.zeros((1,10000,3),dtype=np.uint8)))
    def test_mil_preserves_full_bbox_labels_and_order(self):
        self.require();self.assertEqual(guard_net.aggregate([-.2,2.,-1.,-3.],[2,2]),[2.,-1.])
if __name__=='__main__':unittest.main()
