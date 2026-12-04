import collections,hashlib,json,pathlib,sys,time
from unittest.mock import patch
import cv2
from common import ROOT,REPO,OLD,read,save
sys.path.insert(0,str(REPO))
def main():
    from src.web.backend import app as api
    from radu_guard import recognize_guarded
    from src.cv.ocr_engine import recognize as current
    inputs=read(OLD/'pipeline-smoke-inputs.json');out=ROOT/'pipeline-smoke';out.mkdir(exist_ok=False);records=[]
    for i,j in enumerate(inputs):
        image=cv2.imread(j['image']);assert image is not None;docs={};seconds={};order=['current','guard'] if i%2==0 else ['guard','current']
        for mode in order:
            session=hashlib.sha256(('korean-guard|'+mode+'|'+j['page_id']).encode()).hexdigest()[:32]
            def recognize(a,engine,device=None):return recognize_guarded(a,device,diagnostic=True) if mode=='guard' else current(a,engine,device)
            start=time.perf_counter()
            with patch.object(api,'OUT',out),patch.object(api,'recognize',recognize):doc=api._analyze(image.copy(),'paddleocrvl16routed','gpu:0',session,pathlib.Path(j['image']),pathlib.Path(j['image']).name)
            assert not any(w['code']=='ocr_unavailable' for w in doc['warnings']),doc['warnings'];docs[mode]=doc;seconds[mode]=time.perf_counter()-start
        assert [r['bbox'] for r in docs['current']['ocr']['lines']]==[r['bbox'] for r in docs['guard']['ocr']['lines']]
        record=dict(j,order=order,current_seconds=seconds['current'],guard_seconds=seconds['guard'],current_document='pipeline-smoke/'+docs['current']['session_id']+'.json',
            guard_document='pipeline-smoke/'+docs['guard']['session_id']+'.json',processed='pipeline-smoke/'+docs['guard']['session_id']+'.processed.jpg',
            boxes=len(docs['guard']['ocr']['lines']),current_routes=docs['current']['ocr']['metadata']['route_counts'],guard_routes=docs['guard']['ocr']['metadata']['route_counts'],
            Text_elements=sum(e.get('source')=='paddleocrvl16routed' for e in docs['guard']['elements']),relations=len(docs['guard']['relations']),bbox_mapping_identical=True)
        records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    save('pipeline-smoke.json',records)
if __name__=='__main__':main()
