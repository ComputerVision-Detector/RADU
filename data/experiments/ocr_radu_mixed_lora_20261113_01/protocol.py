"""Pure data/selection rules. No model output can enter label extraction."""
import math,re,unicodedata
DOMAINS=('mixed','fc_a','hdbpmn')
def unique_annotation(paths):
    if len(paths)>1:raise ValueError('ambiguous native annotation; do not guess')
    return paths[0] if paths else None
def norm(x):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()
def fc_regions(annotations,image_id):
    out=[]
    for a in annotations:
        if a['image_id']!=image_id or a.get('category')!='text':continue
        x,y,w,h=a['bbox'];out.append(dict(region_id='gt-'+str(a['id']),annotation_id=str(a['id']),text=a.get('text'),bbox=[x,y,x+w,y+h]))
    return out
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def overlaps_neighbor(box,others):
    for b in others:
        x=[max(box[0],b[0]),max(box[1],b[1]),min(box[2],b[2]),min(box[3],b[3])]
        if area(x)/max(1,area(b))>=.1:return True
    return False
def box_reason(b,w,h):
    if len(b)!=4 or not all(math.isfinite(v) for v in b):return 'nonfinite_box'
    if b[0]<0 or b[1]<0 or b[2]>w or b[3]>h:return 'outside_image'
    if b[2]-b[0]<2 or b[3]-b[1]<2:return 'invalid_or_tiny_box'
    return None
def domain_weights(counts):
    if set(counts)!=set(DOMAINS) or any(n<=0 for n in counts.values()):raise ValueError('all three train domains required')
    n=sum(counts.values());mass={'mixed':.5,'fc_a':.25,'hdbpmn':.25}
    return {d:n*mass[d]/counts[d] for d in counts}
def qualifies(parent,candidate):
    for d in DOMAINS:
        a,b=parent[d],candidate[d]
        if b.get('failures',0) or b.get('limits',0):return False
        if b['chars']!=a['chars'] or b['errors']>a['errors'] or b['exact']<a['exact']:return False
        if b.get('full_cer',0)>a.get('full_cer',0)+.005:return False
    ak,bk=parent['mixed'].get('korean_cer'),candidate['mixed'].get('korean_cer')
    if ak is not None and bk is not None and bk>ak+.005:return False
    return any((parent[d]['errors']-candidate[d]['errors'])/parent[d]['chars']>=.005 for d in ['fc_a','hdbpmn'])
