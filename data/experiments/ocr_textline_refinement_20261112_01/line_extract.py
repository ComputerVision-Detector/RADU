"""Text proposals plus image support; no reference/output arguments enter this module."""
import math
import cv2
import numpy as np

CONFIG={'score_min':.60,'min_height':32,'min_width':48,'max_rows':6,
        'coverage_min':.85,'pad_height_fraction':.08,'max_packed_aspect':30}
VERSION='detector-supported-lines-v1'
cv2.setNumThreads(2)


def clip_box(box,width,height):
    b=[max(0,math.floor(box[0])),max(0,math.floor(box[1])),min(width,math.ceil(box[2])),min(height,math.ceil(box[3]))]
    return b if b[2]>b[0] and b[3]>b[1] else None


def ink_mask(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    threshold,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    border=np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])
    ink=(bw==0 if np.median(border)>threshold else bw!=0).astype('uint8')
    h,w=ink.shape
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(12,int(w*.8))),np.uint8))
    vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((max(12,int(h*.9)),1),np.uint8))
    return ink & ~(horizontal|vertical)


def support(rgb,box,main_height):
    b=clip_box(box,rgb.shape[1],rgb.shape[0])
    if b is None:return dict(text_like=False,reason='invalid_box')
    a=rgb[b[1]:b[3],b[0]:b[2]];mask=ink_mask(a);h,w=mask.shape
    _,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    comps=[s for s in stats[1:] if s[4]>=3 and s[3]>=2]
    if not comps:return dict(text_like=False,reason='no_glyph_support',ink_pixels=int(mask.sum()))
    heights=[int(c[3]) for c in comps];tall=max(heights)
    rounded=sum(.65<=c[2]/max(1,c[3])<=1.5 for c in comps)/len(comps)
    dots=len(comps)>=2 and rounded>=.75 and tall<=max(3,main_height*.22)
    xs=[int(c[0]) for c in comps];ends=[int(c[0]+c[2]) for c in comps];span=max(ends)-min(xs)
    structured=len(comps)>=2 or span>=1.35*tall
    good=tall>=max(3,h*.22) and structured and mask.sum()>=max(5,h*w*.004) and not dots
    return dict(text_like=bool(good),reason='supported_text' if good else 'dots_or_weak_stroke_support',
                components=len(comps),max_glyph_height=tall,span=span,round_fraction=rounded,
                repeated_small_dots=bool(dots),ink_pixels=int(mask.sum()))


def row_count(boxes):
    groups=[]
    for box in sorted(boxes,key=lambda b:b[3]):
        height=box[3]-box[1];found=False
        for group in groups:
            representative=group[0];rh=representative[3]-representative[1]
            if abs(box[3]-representative[3])<=.35*min(height,rh) and abs(box[1]-representative[1])<=.7*max(height,rh):
                group.append(box);found=True;break
        if not found:groups.append([box])
    return len(groups)


def order_boxes(boxes):
    def gaps(indices,axis):
        intervals=sorted((boxes[i][axis],boxes[i][axis+2],i) for i in indices)
        end=intervals[0][1];best=None
        for low,high,index in intervals[1:]:
            if low>end and (best is None or low-end>best[0]):best=(low-end,(low+end)/2)
            end=max(end,high)
        return best
    def recurse(indices):
        if len(indices)<2:return indices
        for axis in [1,0]:
            gap=gaps(indices,axis)
            if gap:
                middle=gap[1];left=[i for i in indices if boxes[i][axis+2]<=middle]
                right=[i for i in indices if boxes[i][axis]>=middle]
                if left and right and len(left)+len(right)==len(indices):return recurse(left)+recurse(right)
        return sorted(indices,key=lambda i:((boxes[i][1]+boxes[i][3])/2,boxes[i][0]))
    return recurse(list(range(len(boxes))))


def eligible(rgb):
    h,w=rgb.shape[:2]
    return h>=CONFIG['min_height'] and w>=CONFIG['min_width'] and 1<=w/h<=40


def propose(rgb,detection):
    h,w=rgb.shape[:2]
    if detection.get('error'):raise RuntimeError('ROI detector failure: '+detection['error'])
    def fallback(reason,**extra):return dict(action='whole',reason=reason,boxes=[],version=VERSION,**extra)
    if not eligible(rgb):return fallback('small_or_vertical')
    raw=[];rejected=[]
    for polygon,score in zip(detection['polygons'],detection['scores']):
        xs=[p[0] for p in polygon];ys=[p[1] for p in polygon]
        b=clip_box([min(xs),min(ys),max(xs),max(ys)],w,h)
        if b is None or score<CONFIG['score_min']:
            rejected.append(dict(bbox=b,score=score,reason='low_score_or_invalid'));continue
        raw.append(dict(bbox=b,score=score))
    if len(raw)<2:return fallback('fewer_than_two_proposals',raw=raw,rejected=rejected)
    main_height=float(np.median([b['bbox'][3]-b['bbox'][1] for b in raw]))
    accepted=[]
    for row in raw:
        evidence=support(rgb,row['bbox'],main_height)
        if not evidence['text_like']:
            rejected.append(dict(row,reason=evidence['reason'],support=evidence));continue
        b=row['bbox'];pad=max(1,round((b[3]-b[1])*CONFIG['pad_height_fraction']))
        box=clip_box([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],w,h)
        accepted.append(dict(row,crop_bbox=box,support=evidence))
    boxes=[a['crop_bbox'] for a in accepted]
    if len(boxes)<2:return fallback('fewer_than_two_supported',raw=raw,accepted=accepted,rejected=rejected)
    count=row_count([a['bbox'] for a in accepted])
    if count<2:return fallback('one_text_level',accepted=accepted,rejected=rejected)
    if count>CONFIG['max_rows'] or len(boxes)>12:return fallback('too_many_levels',accepted=accepted,rejected=rejected)
    mask=ink_mask(rgb);covered=np.zeros((h,w),dtype='uint8')
    for b in boxes:covered[b[1]:b[3],b[0]:b[2]]=1
    coverage=float((mask*covered).sum()/max(1,mask.sum()))
    if coverage<CONFIG['coverage_min']:return fallback('uncovered_ink',accepted=accepted,rejected=rejected,ink_coverage=coverage)
    order=order_boxes(boxes)
    return dict(action='split',reason='supported_multiple_levels',boxes=[boxes[i] for i in order],
                accepted=[accepted[i] for i in order],rejected=rejected,rows=count,ink_coverage=coverage,version=VERSION)
