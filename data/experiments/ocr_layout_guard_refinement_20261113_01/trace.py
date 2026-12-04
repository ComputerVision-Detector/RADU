"""Post-test read-only traces; never constructs new inference jobs."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from layout import CONFIG,ink_mask,clip_box,_tight,support,separate_levels
ROOT=Path(__file__).resolve().parent

def trace(rgb,box,main_height):
    mask=ink_mask(rgb);events=[]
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
                events.append(dict(box=b,axis='y' if axis==0 else 'x',gap=width,children=children))
                return recurse(children[0],depth+1,axis!=0)+recurse(children[1],depth+1,axis!=0)
        return [b]
    leaves=recurse(box,0);accepted=[];details=[]
    for leaf in leaves:
        b=_tight(mask,leaf,CONFIG['pad']);ev=support(rgb,b,main_height) if b else {}
        yes=bool(b and ev['text_like'] and ev['components']>=CONFIG['min_child_components'] and ev['max_glyph_height']>=max(4,main_height*CONFIG['min_child_height_fraction']))
        if yes:accepted.append(b)
        details.append(dict(partition=leaf,tight=b,support=ev,accepted=yes))
    covered=np.zeros_like(mask)
    for b in accepted:covered[b[1]:b[3],b[0]:b[2]]=1
    parent=mask[box[1]:box[3],box[0]:box[2]]
    return dict(events=events,leaves=details,accepted=accepted,separate_levels=separate_levels(accepted),
        ink_coverage=float((mask*covered)[box[1]:box[3],box[0]:box[2]].sum()/max(1,parent.sum())))

def main():
    anchors=json.load(open(ROOT/'anchor-results.json'));allcases={c['id']:c for c in json.load(open(ROOT/'test-cases.json'))};out={}
    for label,v in anchors.items():
        c=allcases[v['case_id']];rgb=np.array(Image.open(c['crop_path']).convert('RGB'));p=c['plans']['2']
        main=float(np.median([r['bbox'][3]-r['bbox'][1] for r in p['parents']]))
        parents=[];content=[]
        for r in p['parents']:
            b=r['bbox'];pad=max(1,round((b[3]-b[1])*.08));box=clip_box([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],rgb.shape[1],rgb.shape[0])
            parents.append(dict(original=r,trace=trace(rgb,box,main)))
            for child in r['children']:content.append(_tight(ink_mask(rgb),child,0) or child)
        out[label]=dict(reason=p['reason'],parents=parents,global_content_boxes=content,global_separate_levels=separate_levels(content),
                        post_test_diagnostic_only=True,new_model_calls=0)
    (ROOT/'anchor-traces.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:dict(reason=v['reason'],content=v['global_content_boxes'],parents=[dict(leaves=len(p['trace']['leaves']),accepted=len(p['trace']['accepted']),levels=p['trace']['separate_levels'],coverage=p['trace']['ink_coverage']) for p in v['parents']]) for k,v in out.items()}))
if __name__=='__main__':main()
