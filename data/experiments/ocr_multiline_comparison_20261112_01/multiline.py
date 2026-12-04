"""Image-only conservative row segmentation and explicit evaluation scope helpers."""
import re
import unicodedata
from collections import Counter

VERSION='blank-row-v1'
CONFIG={'max_rows':4,'vertical_aspect_limit':.7,'minimum_gap_fraction':.035,
        'fraction_bar_width_fraction':.28,'substantial_neighbor_fraction':.1,'complete_gt_fraction':.95}


def normalize(text):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',text)).strip()


def plan(rgb):
    import cv2
    import numpy as np
    h,w=rgb.shape[:2]
    def whole(reason):return {'bounds':[0,h],'rows':1,'reason':reason,'version':VERSION}
    if min(h,w)<12 or w/max(1,h)<CONFIG['vertical_aspect_limit']:return whole('small_or_vertical')
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    threshold,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    border=np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])
    ink=(bw==0 if np.median(border)>threshold else bw!=0).astype('uint8')
    if ink.sum()<12:return whole('blank_or_sparse')
    bars=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(12,int(w*.28))),np.uint8))
    _,labels,stats,centers=cv2.connectedComponentsWithStats(bars,8)
    for x,y,cw,ch,pixels in stats[1:]:
        if cw<w*.28 or ch>h*.15 or not .3*h<y+ch/2<.7*h:continue
        if ink[:y,x:x+cw].sum()>=6 and ink[y+ch:,x:x+cw].sum()>=6:
            return whole('fraction_or_internal_bar')
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(12,int(w*.65))),np.uint8))
    vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((max(12,int(h*.8)),1),np.uint8))
    clean=ink & ~(horizontal|vertical)
    active=clean.sum(axis=1)>=max(2,w*.012)
    minimum_gap=max(2,int(h*.035))
    runs=[];start=None
    for y,value in enumerate(list(active)+[False]):
        if value and start is None:start=y
        elif not value and start is not None:runs.append([start,y]);start=None
    merged=[]
    for lo,hi in runs:
        if merged and lo-merged[-1][1]<minimum_gap:merged[-1][1]=hi
        else:merged.append([lo,hi])
    bands=[(lo,hi) for lo,hi in merged if hi-lo>=max(3,h*.065) and clean[lo:hi].sum()>=max(8,h*w*.001)]
    if not 2<=len(bands)<=CONFIG['max_rows']:return whole('one_row_or_uncertain_count')
    _,labels,stats,centers=cv2.connectedComponentsWithStats(clean,8)
    cuts=[]
    for left,right in zip(bands,bands[1:]):
        gap=[y for y in range(left[1],right[0]) if clean[y].sum()<=max(1,w*.005)]
        if len(gap)<minimum_gap:return whole('no_clear_gap')
        middle=(left[1]+right[0])/2;cut=min(gap,key=lambda y:abs(y-middle))
        if any(y<cut<y+ch and pixels>=8 and ch>=3 for x,y,cw,ch,pixels in stats[1:]):
            return whole('component_crosses_cut')
        cuts.append(int(cut))
    bounds=[0]+cuts+[h]
    if any(b-a<6 for a,b in zip(bounds,bounds[1:])):return whole('thin_strip')
    maxh=max(b-a for a,b in zip(bounds,bounds[1:]));gap=max(4,int(maxh*.15))
    if (w*len(bands)+gap*(len(bands)-1))/maxh>30:return whole('packed_aspect_limit')
    return {'bounds':bounds,'rows':len(bounds)-1,'reason':'clear_blank_rows','version':VERSION}


def strips(rgb,bounds):return [rgb[a:b].copy() for a,b in zip(bounds,bounds[1:])]


def pack(parts,gap,background):
    import numpy as np
    height=max(p.shape[0] for p in parts);width=sum(p.shape[1] for p in parts)+gap*(len(parts)-1)
    result=np.empty((height,width,3),dtype=np.uint8);result[:]=background;offset=0
    for part in parts:
        h,w=part.shape[:2];top=(height-h)//2
        result[top:top+h,offset:offset+w]=part;offset+=w+gap
    return result


def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersect(a,b):return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def scope(box,gts):
    fractions=[area(intersect(box,g['bbox']))/max(1,area(g['bbox'])) for g in gts]
    substantial=[v for v in fractions if v>=.1]
    if not substantial:return 'unmatched'
    if len(substantial)>1:return 'multi_complete_gt' if min(substantial)>=.95 else 'multi_partial_gt'
    return 'complete_single_gt' if substantial[0]>=.95 else 'partial_gt'


def word_presence(words,text):
    text=normalize(text);refs=Counter(normalize(w) for w in words)
    found=sum(min(count,len(re.findall(r'(?<!\w)'+re.escape(word)+r'(?!\w)',text))) for word,count in refs.items())
    return found,sum(refs.values())
