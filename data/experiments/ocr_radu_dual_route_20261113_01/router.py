"""Image-only lightweight proxy classifier and conservative two-expert routing."""
import math
import numpy as np
from PIL import Image
VERSION='rgb-hog-proxy-v1'
class ModeStates:
    """Restore independent policy state outside paired measurement, without inference."""
    def __init__(self):self.last={'parent':'parent','router':'parent'}
    def enter(self,mode,engine):engine.activate(self.last[mode])
    def leave(self,mode,engine):self.last[mode]=engine.active
def validate_jobs(jobs):
    if any(set(j)!=set(['id','image','crop_sha256']) for j in jobs):raise ValueError('runtime jobs must not include GT/domain/OCR or source metadata')
    if len({j['id'] for j in jobs})!=len(jobs):raise ValueError('duplicate bbox IDs')
    return True
def features(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<1:raise ValueError('RGB ndarray only; no GT or metadata')
    if rgb.dtype!=np.uint8:raise ValueError('expected uint8 RGB')
    h,w=rgb.shape[:2];im=Image.fromarray(rgb);im.thumbnail((128,32),Image.Resampling.BILINEAR)
    border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]);bg=np.median(border,axis=0).astype('uint8')
    canvas=Image.new('RGB',(128,32),tuple(map(int,bg)));canvas.paste(im,((128-im.width)//2,(32-im.height)//2))
    a=np.asarray(canvas,dtype=np.float32)/255.;gray=a@np.array([.299,.587,.114],dtype=np.float32)
    gy,gx=np.gradient(gray);mag=np.sqrt(gx*gx+gy*gy);angle=(np.arctan2(gy,gx)%np.pi)*9/np.pi;bins=np.minimum(8,angle.astype(int))
    hog=[]
    for y in range(0,32,8):
        for x in range(0,128,8):hog.extend(np.bincount(bins[y:y+8,x:x+8].ravel(),weights=mag[y:y+8,x:x+8].ravel(),minlength=9))
    hog=np.asarray(hog,dtype=np.float32);hog/=np.linalg.norm(hog)+1e-6
    pool=gray.reshape(8,4,32,4).mean(axis=(1,3)).ravel()
    sample=rgb[::max(1,h//64),::max(1,w//128)].astype('float32')/255.
    stats=np.concatenate([sample.mean((0,1)),sample.std((0,1)),np.percentile(sample,[10,50,90],axis=(0,1)).ravel(),bg/255.,
        [math.log1p(w),math.log1p(h),math.log(w/h),float(gray.mean()),float(gray.std()),float(mag.mean())]])
    out=np.concatenate([hog,pool,gray.mean(axis=0)[::4],gray.mean(axis=1)[::2],stats]).astype('float32')
    if not np.isfinite(out).all():raise ValueError('nonfinite image features')
    return out
def probability(vector,artifact):
    x=np.asarray(vector,dtype='float64')
    if 'feature_indices' in artifact:x=x[artifact['feature_indices']]
    z=float(((x-np.asarray(artifact['mean']))/np.asarray(artifact['scale']))@np.asarray(artifact['coef'])+artifact['intercept'])
    return float(1/(1+np.exp(-np.clip(z,-700,700))))
def choose(score,aspect,policy,hangul_score=0.):
    if not math.isfinite(score) or not math.isfinite(aspect) or not 0<=score<=1 or aspect<=0:raise ValueError('invalid classifier score/aspect')
    if policy.get('enabled') is False:return 'parent'
    wide=policy['max_aspect'] is not None and aspect>policy['max_aspect']
    if not math.isfinite(hangul_score) or not 0<=hangul_score<=1:raise ValueError('invalid Hangul score')
    hangul=policy.get('max_hangul') is not None and hangul_score>policy['max_hangul']
    return 'diagram' if score>=policy['threshold'] and not wide and not hangul else 'parent'
def group_plan(choices):
    if any(c not in ['parent','diagram'] for c in choices):raise ValueError('unknown expert')
    return [(name,[i for i,c in enumerate(choices) if c==name]) for name in ['parent','diagram'] if name in choices]
def restore(indexed,size):
    if len(indexed)!=size or sorted(i for i,_ in indexed)!=list(range(size)):raise ValueError('missing or duplicate bbox output')
    out=[None]*size
    for i,value in indexed:out[i]=value
    return out
