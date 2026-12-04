"""Image-only fraction protection and hierarchical text-block refinement."""
import sys
from pathlib import Path
import cv2,numpy as np

PREVIOUS=Path(__file__).resolve().parent.parent/'ocr_textline_refinement_20261112_01'
sys.path.insert(0,str(PREVIOUS))
from line_extract import clip_box,ink_mask,support,row_count,order_boxes,eligible

CONFIG={'score_min':.60,'coverage_min':.85,'parent_coverage_min':.90,
        'max_depth':3,'max_nodes':12,'gap_min':2,'pad':1,
        'fraction_min_width':.26,'fraction_max_width':.86,'bar_darkness_tolerance':25,'duplicate_ink_fraction':.85,
        'level_x_overlap':.25,'level_y_overlap_max':.10,
        'min_child_components':2,'min_child_height_fraction':.18,
        'max_packed_aspect':30}
VERSION='layout-guard-v2'
cv2.setNumThreads(2)


def raw_ink(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    threshold,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    border=np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])
    return (bw==0 if np.median(border)>threshold else bw!=0).astype('uint8')


def math_guard(rgb):
    mask=raw_ink(rgb);textmask=ink_mask(rgb);h,w=mask.shape
    if min(h,w)<12:return dict(protected=False,bars=[])
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    darkness=float(np.percentile(gray[mask>0],25)) if mask.any() else 0
    lines=cv2.HoughLinesP(mask*255,1,np.pi/360,threshold=max(10,int(w*.17)),
         minLineLength=max(14,int(w*CONFIG['fraction_min_width'])),maxLineGap=2)
    bars=[]
    for row in [] if lines is None else lines:
        x1,y1,x2,y2=map(int,row[0]);left,right=sorted([x1,x2]);width=right-left;y=int(round((y1+y2)/2))
        if not CONFIG['fraction_min_width']*w<=width<=CONFIG['fraction_max_width']*w:continue
        if abs(y2-y1)>max(2,width*.055) or not .15*h<y<.85*h:continue
        xx=np.arange(left,right+1);yy=np.rint(y1+(xx-x1)*(y2-y1)/(x2-x1)).astype(int)
        bar_intensity=float(np.median(gray[np.clip(yy,0,h-1),xx]))
        if bar_intensity>darkness+CONFIG['bar_darkness_tolerance']:continue
        top=textmask[max(0,y-int(h*.6)):max(0,y-3),left:right]
        bottom=textmask[min(h,y+4):min(h,y+int(h*.6)),left:right]
        if not top.size or not bottom.size:continue
        needed=max(10,int(width*h*.008))
        shared=int((top.any(axis=0)&bottom.any(axis=0)).sum())
        if top.sum()>=needed and bottom.sum()>=needed and shared>=max(3,width*.03):
            bars.append(dict(line=[x1,y1,x2,y2],above=int(top.sum()),below=int(bottom.sum()),shared_columns=shared,bar_intensity=bar_intensity))
    return dict(protected=bool(bars),bars=bars)


def _tight(mask,box,pad=1):
    b=clip_box(box,mask.shape[1],mask.shape[0])
    if b is None:return None
    ys,xs=np.where(mask[b[1]:b[3],b[0]:b[2]])
    if not len(xs):return None
    return [max(b[0],int(xs.min())+b[0]-pad),max(b[1],int(ys.min())+b[1]-pad),
            min(b[2],int(xs.max())+b[0]+1+pad),min(b[3],int(ys.max())+b[1]+1+pad)]


def separate_levels(boxes):
    # Two different baselines need vertically separate ink over shared x extent.
    # Staggered words on a single baseline do not provide this evidence.
    for i,a in enumerate(boxes):
        for b in boxes[i+1:]:
            x=max(0,min(a[2],b[2])-max(a[0],b[0]))
            y=max(0,min(a[3],b[3])-max(a[1],b[1]))
            if x>=CONFIG['level_x_overlap']*min(a[2]-a[0],b[2]-b[0]) and y<=CONFIG['level_y_overlap_max']*min(a[3]-a[1],b[3]-b[1]):
                return True
    return False


def refine_block(rgb,box,main_height):
    mask=ink_mask(rgb);box=clip_box(box,rgb.shape[1],rgb.shape[0])
    if box is None:return []
    def recurse(b,depth,allow_x=True):
        if depth>=CONFIG['max_depth']:return [b]
        a=mask[b[1]:b[3],b[0]:b[2]];mass=int(a.sum())
        if mass<10:return [b]
        for axis in ([0,1] if allow_x else [0]):
            proj=a.sum(axis=1-axis);positions=np.where(proj>0)[0]
            if not len(positions):continue
            gaps=[];start=None
            for p in range(int(positions[0]),int(positions[-1])+1):
                if proj[p]==0 and start is None:start=p
                elif proj[p]!=0 and start is not None:
                    if p-start>=CONFIG['gap_min']:gaps.append((p-start,(p+start)//2))
                    start=None
            for width,cut in sorted(gaps,reverse=True):
                if axis==0:
                    if cut<4 or a.shape[0]-cut<4:continue
                    parts=[a[:cut],a[cut:]];split=b[1]+cut
                    children=[[b[0],b[1],b[2],split],[b[0],split,b[2],b[3]]]
                else:
                    if min(cut,a.shape[1]-cut)<max(8,a.shape[1]*.18):continue
                    parts=[a[:,:cut],a[:,cut:]];split=b[0]+cut
                    children=[[b[0],b[1],split,b[3]],[split,b[1],b[2],b[3]]]
                if min(int(p.sum()) for p in parts)<max(4,mass*.03):continue
                # Once separate rows exist, keep words/glyphs in each row together.
                return recurse(children[0],depth+1,axis!=0)+recurse(children[1],depth+1,axis!=0)
        return [b]
    leaves=recurse(box,0);accepted=[]
    for leaf in leaves:
        b=_tight(mask,leaf,CONFIG['pad'])
        if b:
            evidence=support(rgb,b,main_height)
            if evidence['text_like'] and evidence['components']>=CONFIG['min_child_components'] and evidence['max_glyph_height']>=max(4,main_height*CONFIG['min_child_height_fraction']):accepted.append(b)
    if len(accepted)<2 or not separate_levels(accepted):return [box]
    covered=np.zeros_like(mask)
    for b in accepted:covered[b[1]:b[3],b[0]:b[2]]=1
    parent=mask[box[1]:box[3],box[0]:box[2]]
    used=(mask*covered)[box[1]:box[3],box[0]:box[2]]
    if used.sum()/max(1,parent.sum())<CONFIG['parent_coverage_min']:return [box]
    return accepted


def deduplicate(rgb,nodes):
    mask=ink_mask(rgb);kept=[];removed=[]
    def mass(n):
        b=n['bbox'];return int(mask[b[1]:b[3],b[0]:b[2]].sum())
    for node in sorted(nodes,key=lambda n:(mass(n),n['score']),reverse=True):
        b=node['bbox'];total=mass(node)
        covered=np.zeros((b[3]-b[1],b[2]-b[0]),dtype='uint8')
        for old in kept:
            o=old['bbox'];x1,y1=max(b[0],o[0]),max(b[1],o[1]);x2,y2=min(b[2],o[2]),min(b[3],o[3])
            if x2>x1 and y2>y1:covered[y1-b[1]:y2-b[1],x1-b[0]:x2-b[0]]=1
        fraction=float((mask[b[1]:b[3],b[0]:b[2]]*covered).sum()/max(1,total))
        if kept and fraction>=CONFIG['duplicate_ink_fraction']:
            removed.append(dict(node,duplicate_fraction=fraction))
        else:kept.append(node)
    return kept,removed


def propose(rgb,detection):
    guard=math_guard(rgb)
    def whole(reason,**extra):return dict(action='whole',reason=reason,boxes=[],math_guard=guard,version=VERSION,**extra)
    if guard['protected']:return whole('math_structure_protected')
    if detection.get('error'):raise RuntimeError(detection['error'])
    if not eligible(rgb):return whole('small_or_vertical')
    h,w=rgb.shape[:2];raw=[];rejected=[]
    for poly,score in zip(detection['polygons'],detection['scores']):
        xs=[p[0] for p in poly];ys=[p[1] for p in poly];b=clip_box([min(xs),min(ys),max(xs),max(ys)],w,h)
        if b is None or score<CONFIG['score_min']:continue
        raw.append(dict(bbox=b,score=score))
    if not raw:return whole('no_supported_proposals')
    main=float(np.median([r['bbox'][3]-r['bbox'][1] for r in raw]));nodes=[];parents=[]
    for index,r in enumerate(raw):
        s=support(rgb,r['bbox'],main)
        if not s['text_like']:rejected.append(dict(r,support=s));continue
        b=r['bbox'];pad=max(1,round((b[3]-b[1])*.08));p=clip_box([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],w,h)
        children=refine_block(rgb,p,main)
        parents.append(dict(r,parent=index,children=children,support=s))
        for child in children:nodes.append(dict(bbox=child,score=r['score'],parent=index))
    nodes,duplicates=deduplicate(rgb,nodes)
    if len(nodes)<2:return whole('one_supported_region',parents=parents,rejected=rejected,duplicates=duplicates)
    mask=ink_mask(rgb);content=[_tight(mask,n['bbox'],0) or n['bbox'] for n in nodes]
    if not separate_levels(content):return whole('one_text_level',parents=parents,rejected=rejected,duplicates=duplicates)
    if len(nodes)>CONFIG['max_nodes']:return whole('too_many_regions',parents=parents)
    covered=np.zeros_like(mask)
    for n in nodes:
        b=n['bbox'];covered[b[1]:b[3],b[0]:b[2]]=1
    coverage=float((mask*covered).sum()/max(1,mask.sum()))
    if coverage<CONFIG['coverage_min']:return whole('uncovered_ink',parents=parents,ink_coverage=coverage)
    order=order_boxes(content)
    return dict(action='split',reason='hierarchical_text_regions',boxes=[nodes[i]['bbox'] for i in order],
                regions=[nodes[i] for i in order],parents=parents,duplicates=duplicates,rejected=rejected,
                math_guard=guard,ink_coverage=coverage,version=VERSION)
