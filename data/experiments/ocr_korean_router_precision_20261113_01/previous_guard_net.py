"""Pixel-only script guard. Full-bbox multiple-instance training, no OCR output input."""
import numpy as np
from PIL import Image
HEIGHT=64;WIDTH=256;STRIDE=192;MAX_TILES=32
def tiles(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<1:raise ValueError('nonempty uint8 RGB only')
    h,w=rgb.shape[:2];width=max(1,round(w*HEIGHT/h))
    starts=list(range(0,max(1,width-WIDTH+1),STRIDE))
    if width>WIDTH and starts[-1]!=width-WIDTH:starts.append(width-WIDTH)
    if len(starts)>MAX_TILES:return None
    gray=np.asarray(Image.fromarray(rgb).convert('L').resize((width,HEIGHT),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    dark,white=np.percentile(gray,[1,98]);dark=dark if white-dark>=.1 else 0.
    ink=np.clip((white-gray)/max(.1,white-dark),0,1);out=[]
    for start in starts:
        a=np.zeros((1,HEIGHT,WIDTH),dtype=np.uint8);part=ink[:,start:start+WIDTH];a[0,:,:part.shape[1]]=np.rint(part*255).astype(np.uint8);out.append(a)
    return np.stack(out)
def aggregate(logits,counts):
    if not counts or min(counts)<=0 or sum(counts)!=len(logits):raise ValueError('tile output count mismatch')
    result=[];start=0
    for n in counts:result.append(max(logits[start:start+n]));start+=n
    return result
def model():
    import torch
    class ScriptGuard(torch.nn.Module):
        def __init__(self):
            super().__init__();layers=[];last=1
            for c in [32,64,96,128]:layers.extend([torch.nn.Conv2d(last,c,3,2,1),torch.nn.ReLU()]);last=c
            self.features=torch.nn.Sequential(*layers);self.head=torch.nn.Linear(256,1)
        def forward(self,x):
            x=self.features(x);return self.head(torch.cat([x.amax((2,3)),x.mean((2,3))],1)).flatten()
    return ScriptGuard()
class KoreanGuard:
    def __init__(self,path,device='cuda:0'):
        import torch
        from safetensors.torch import load_file
        self.torch=torch;self.device=device;self.net=model().to(device);self.net.load_state_dict(load_file(str(path),device=device));self.net.eval();self.net.requires_grad_(False)
    def score_arrays(self,arrays):
        result=[]
        for start in range(0,len(arrays),32):
            group=arrays[start:start+32];valid=[(i,a) for i,a in enumerate(group) if a is not None];values=[1.]*len(group)
            if valid:
                x=self.torch.from_numpy(np.concatenate([a for _,a in valid])).to(self.device).float()/255.
                with self.torch.inference_mode():p=self.net(x)
                logits=aggregate(p.cpu().tolist(),[len(a) for _,a in valid])
                for (i,_),z in zip(valid,logits):values[i]=float(1/(1+np.exp(-np.clip(z,-700,700))))
            result.extend(values)
        return result
    def score_jobs(self,jobs):
        arrays=[]
        for j in jobs:
            if set(j)!=set(['id','image','crop_sha256']):raise ValueError('runtime jobs cannot contain GT/source/OCR metadata')
            with Image.open(j['image']) as im:arrays.append(tiles(np.array(im.convert('RGB'))))
        return self.score_arrays(arrays)
