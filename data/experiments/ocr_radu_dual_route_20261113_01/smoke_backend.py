"""Actual RADU preprocessing→structure→routed OCR→relations, isolated session outputs."""
import hashlib,json,pathlib,sys,time
from unittest.mock import patch
import cv2
from prepare import ROOT,REPO,read,save,sha
sys.path.insert(0,str(REPO))
def main():
    from src.web.backend import app as api
    rows=read(ROOT/'test-rows.json');native=[r for r in rows if r['scope']=='native']
    pools=[('korean',[r for r in native if r['domain']=='mixed']),('english_diagram',[r for r in native if r['domain']=='hdbpmn']),
        ('math_text',[r for r in native if r['domain']=='fc_a' and ('sqrt' in r['reference'] or 'delta=b' in r['reference'])]),
        ('code_i_zero',[r for r in native if r['domain']=='fc_a' and 'i=0' in r['reference'].replace(' ','')])]
    selected=[]
    for label,pool in pools:
        r=min(pool,key=lambda r:hashlib.sha256(('page-smoke-v1|'+r['page_id']).encode()).hexdigest());selected.append(dict(kind=label,page_id=r['page_id'],image=r['source_image'],sha256=r['source_sha256']))
    save('pipeline-smoke-inputs.json',selected);out=ROOT/'pipeline-smoke';out.mkdir(exist_ok=False);records=[]
    for i,j in enumerate(selected):
        assert sha(j['image'])==j['sha256'];image=cv2.imread(j['image']);assert image is not None;measured={};documents={}
        modes=['paddleocrvl16lora','paddleocrvl16routed'] if i%2==0 else ['paddleocrvl16routed','paddleocrvl16lora']
        for mode in modes:
            session=hashlib.sha256((j['page_id']+'|'+mode).encode()).hexdigest()[:32];start=time.perf_counter()
            with patch.object(api,'OUT',out):doc=api._analyze(image.copy(),mode,'gpu:0',session,pathlib.Path(j['image']),pathlib.Path(j['image']).name)
            assert not any(w['code']=='ocr_unavailable' for w in doc['warnings']),doc['warnings']
            measured[mode]=time.perf_counter()-start;documents[mode]=doc
        document=documents['paddleocrvl16routed'];baseline=documents['paddleocrvl16lora'];session=document['session_id']
        ocr=document['ocr'];assert ocr['engine']=='paddleocrvl16routed';assert all(r['confidence'] is None for r in ocr['lines'])
        assert [r['bbox'] for r in ocr['lines']]==[r['bbox'] for r in baseline['ocr']['lines']],'actual detector/crop order differs between paired modes'
        elements=[e for e in document['elements'] if e.get('source')=='paddleocrvl16routed'];assert len(elements)==len(ocr['lines'])
        records.append(dict(j,session_id=session,seconds=measured['paddleocrvl16routed'],baseline_seconds=measured['paddleocrvl16lora'],baseline_lines=len(baseline['ocr']['lines']),baseline_session_id=baseline['session_id'],order=modes,paired_bbox_mapping_identical=True,
            lines=len(ocr['lines']),text_elements=len(elements),relations=len(document['relations']),
            route_counts=ocr['metadata']['route_counts'],metadata=ocr['metadata'],document=str((out/(session+'.json')).relative_to(ROOT)),processed=str((out/(session+'.processed.jpg')).relative_to(ROOT)),
            evaluation='functional end-to-end smoke; no page OCR GT mapping after existing preprocessing; not page CER'))
        print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    save('pipeline-smoke.json',records)
if __name__=='__main__':main()
