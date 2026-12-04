"""Conservative region planning and spatially constrained duplicate removal."""
from __future__ import annotations
import re
from src.evaluation.region_pipeline import rect,area,intersection,union_rect


def anchor_box(line):
    box=line.get('bbox')
    if not box:return None
    if isinstance(box[0],(list,tuple)):
        return [min(p[0] for p in box),min(p[1] for p in box),max(p[0] for p in box),max(p[1] for p in box)]
    return box if len(box)==4 else None


def crop_plan(sample,layout,ocr,protocol):
    width,height=sample['width'],sample['height'];kept=[]
    # Collapse redundant nested/near-identical proposals, preserving detector order.
    for raw in sorted(layout['regions'],key=lambda r:(-r['score'],-area(r['bbox']))):
        box=rect(raw['bbox'],width,height)
        if not box:continue
        if any(intersection(box,r['bbox'])/max(1,min(area(box),area(r['bbox'])))>.95 for r in kept):continue
        kept.append({'bbox':box,'order':raw['order'],'source_ids':[raw['id']],'kinds':[raw['kind']]})
    kept.sort(key=lambda r:r['order'])
    while len(kept)>protocol['max_crops']:
        # Merge adjacent positions in logical order; retain the union and provenance.
        def penalty(i):
            a,b=kept[i]['bbox'],kept[i+1]['bbox']
            return area(union_rect(a,b))/max(1,area(a)+area(b))
        i=min(range(len(kept)-1),key=penalty);a,b=kept[i:i+2]
        kept[i:i+2]=[{'bbox':union_rect(a['bbox'],b['bbox']),'order':min(a['order'],b['order']),
                     'source_ids':a['source_ids']+b['source_ids'],'kinds':sorted(set(a['kinds']+b['kinds']))}]
    pad_x=round(width*protocol['padding_fraction']);pad_y=round(height*protocol['padding_fraction'])
    for index,r in enumerate(kept):
        x,y,b,bottom=r['bbox'];r['bbox']=rect([x-pad_x,y-pad_y,b+pad_x,bottom+pad_y],width,height)
        r['id']=f'{sample["id"]}-crop-{index+1:02d}'
    anchors=[anchor_box(line) for line in ocr.get('lines',[])];anchors=[b for b in anchors if b]
    covered=sum(any(r['bbox'][0]<=(b[0]+b[2])/2<=r['bbox'][2] and r['bbox'][1]<=(b[1]+b[3])/2<=r['bbox'][3] for r in kept) for b in anchors)
    coverage=covered/len(anchors) if anchors else None
    reasons=[]
    if not kept:reasons.append('no_layout_regions')
    if coverage is None:reasons.append('no_ocr_anchors_to_audit_coverage')
    elif coverage<protocol['minimum_anchor_coverage']:reasons.append('low_predicted_anchor_coverage')
    if len(kept)==1 and area(kept[0]['bbox'])/(width*height)>.85:reasons.append('single_near_full_page_region')
    if kept:
        minimum=protocol['crop_min_pixels'];remaining=max(0,protocol['image_budget_per_page']-minimum*len(kept));total=sum(area(r['bbox']) for r in kept)
        for r in kept:r['max_pixels']=min(protocol['crop_max_pixels'],minimum+int(remaining*area(r['bbox'])/total))
    return {'regions':kept,'anchor_coverage':coverage,'anchors':len(anchors),'covered_anchors':covered,
            'fallback_reasons':reasons,'policy':'full_page' if reasons else 'regions'}


def tile_plan(sample,layout,protocol):
    """Three full-width overlapping tiles; cuts avoid detected text where possible."""
    width,height=sample['width'],sample['height'];cuts=[]
    for target in (height/3,2*height/3):
        positions=range(round(target-height*.08),round(target+height*.08)+1,max(4,height//200))
        def cost(y):
            crossing=sum((r['bbox'][2]-r['bbox'][0])/width for r in layout['regions'] if r['bbox'][1]<y<r['bbox'][3])
            return crossing+abs(y-target)/height*.1
        cuts.append(min(positions,key=cost))
    limits=[0,*cuts,height];overlap=round(height*.025);regions=[]
    for index,(top,bottom) in enumerate(zip(limits,limits[1:])):
        box=[0,max(0,top-(overlap if index else 0)),width,min(height,bottom+(overlap if index<2 else 0))]
        regions.append({'id':f'{sample["id"]}-tile-{index+1:02d}','bbox':box,'order':index,
            'max_pixels':protocol['crop_max_pixels'],'source_ids':[],'kinds':['full_coverage_tile']})
    return {'regions':regions,'anchor_coverage':None,'fallback_reasons':[],'policy':'regions',
            'guarantee':'Union of tiles covers the full original image; no reference-dependent masking'}


def key(text):return re.sub(r'\s+',' ',text).strip()


def stitch(regions):
    """Remove only exact boundary repetition with positive spatial overlap."""
    result=[];removed=[];previous=None
    for region in sorted(regions,key=lambda r:r['order']):
        text=region.get('prediction','');lines=text.strip().splitlines();remove=0
        if previous and intersection(previous['bbox'],region['bbox'])>0:
            before=previous.get('prediction','').strip().splitlines()
            for count in range(1,min(6,len(before),len(lines))+1):
                a='\n'.join(key(x) for x in before[-count:]);b='\n'.join(key(x) for x in lines[:count])
                if a==b and len(re.sub(r'\s+','',a))>=12:remove=count
        if remove:
            removed.append({'from':region['id'],'previous':previous['id'],'text':'\n'.join(lines[:remove]),'reason':'exact_suffix_prefix_in_overlapping_crops'})
        result.append('\n'.join(lines[remove:]));previous=region
    return '\n'.join(x for x in result if x),removed


def repetitive(text):
    text=key(text)
    for size in range(80,min(512,len(text)//3)+1):
        for start in range(0,max(0,len(text)-3*size+1),8):
            a=text[start:start+size]
            if a==text[start+size:start+2*size]==text[start+2*size:start+3*size]:return True
    return False


def validate_annotations(document,inventory):
    """Validate import identity and geometry; verified labels need explicit human fields."""
    if document.get('version')!=1 or not isinstance(document.get('samples'),list):raise ValueError('Unsupported annotation file')
    indexed={s['id']:s for s in inventory['samples']};seen=set()
    for sample in document['samples']:
        identity=sample.get('id')
        if identity not in indexed or identity in seen:raise ValueError('Unknown or duplicate image ID')
        seen.add(identity);original=indexed[identity]
        if sample.get('image_sha256')!=original['sha256']:raise ValueError('Image SHA-256 mismatch')
        if sample.get('status') not in {'draft','verified'}:raise ValueError('Invalid page annotation status')
        regions=sample.get('regions')
        if not isinstance(regions,list):raise ValueError('Regions must be a list')
        ids=set();orders=set()
        for r in regions:
            identity=r.get('id')
            if not isinstance(identity,str) or not identity or identity in ids:raise ValueError('Invalid or duplicate region ID')
            ids.add(identity);box=r.get('bbox');bounds=rect(box,original['width'],original['height'])
            if bounds is None or bounds!=box:raise ValueError('Region must lie within original image bounds')
            order=r.get('order')
            if isinstance(order,bool) or not isinstance(order,int) or order<0 or order in orders:raise ValueError('Invalid or duplicate reading order')
            orders.add(order)
            if not isinstance(r.get('include'),bool) or not isinstance(r.get('text'),str):raise ValueError('Invalid include/text fields')
            if not isinstance(r.get('kind'),str) or not r['kind'].strip():raise ValueError('Region kind must be nonempty text')
            if r.get('status') not in {'draft','verified'}:raise ValueError('Invalid region status')
        if sample['status']=='verified':
            if not (isinstance(sample.get('reviewer'),str) and sample['reviewer'].strip()) or sample.get('human_confirmed') is not True:raise ValueError('Human verification needs reviewer and explicit confirmation')
            if not regions or not any(r['include'] for r in regions):raise ValueError('Verified page needs at least one included region')
            for r in regions:
                if r['status']!='verified':raise ValueError('Every region must be reviewed before page verification')
                if r['include'] and not r['text'].strip():raise ValueError('Included verified regions need independent ground-truth text')
    return document
