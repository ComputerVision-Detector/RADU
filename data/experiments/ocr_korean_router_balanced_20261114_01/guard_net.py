"""Pixel-only script model with full-bbox MIL and spatial context."""
import numpy as np
from previous_guard_net import tiles,aggregate,model as previous_model,KoreanGuard as PreviousGuard
def model():
    import torch
    class SpatialGuard(torch.nn.Module):
        def __init__(self):
            super().__init__();old=previous_model();self.features=old.features;self.head=old.head
            self.context=torch.nn.Linear(1024,1,bias=False);torch.nn.init.zeros_(self.context.weight)
        def warmstart(self,state):
            missing,unexpected=self.load_state_dict(state,strict=False)
            assert missing==['context.weight'] and not unexpected
            torch.nn.init.zeros_(self.context.weight);return self
        def forward(self,x):
            f=self.features(x);pooled=torch.cat([f.amax((2,3)),f.mean((2,3))],1)
            context=torch.nn.functional.adaptive_avg_pool2d(f,(2,4)).flatten(1)
            return (self.head(pooled)+self.context(context)).flatten()
    return SpatialGuard()
class KoreanGuard(PreviousGuard):
    def __init__(self,path,device='cuda:0'):
        import torch
        from safetensors.torch import load_file
        self.torch=torch;self.device=device;self.net=model().to(device)
        self.net.load_state_dict(load_file(str(path),device=device));self.net.eval();self.net.requires_grad_(False)
