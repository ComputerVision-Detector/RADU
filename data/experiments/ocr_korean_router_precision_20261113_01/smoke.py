import hashlib,json,pathlib,sys,time
from unittest.mock import patch
import cv2
from common import ROOT,REPO,OLD,read,save,sha
sys.path.insert(0,str(REPO))
def main():
    from src.web.backend import app as api
    from radu_guard import recognize_comparison
    inputs=read(OLD/'pipeline-smoke-inputs.json');out=ROOT/'pipeline-smoke';out.mkdir(exist_ok=False);records=[];modes=['current','previous','new']
    save('pipeline-code-lock.json',{n:sha(ROOT/n) for n in ['radu_guard.py','page_worker.py','smoke.py']})
    for i,j in enumerate(inputs):
        image=cv2.imread(j['image']);assert image is not None;docs={};seconds={};shift=i%3;order=modes[shift:]+modes[:shift]
        for mode in order:
            session=hashlib.sha256(('korean-precision|'+mode+'|'+j['page_id']).encode()).hexdigest()[:32]
            def recognize(a,engine,device=None):return recognize_comparison(a,device,mode=mode)
            start=time.perf_counter()
            with patch.object(api,'OUT',out),patch.object(api,'recognize',recognize):doc=api._analyze(image.copy(),'paddleocrvl16routed','gpu:0',session,pathlib.Path(j['image']),pathlib.Path(j['image']).name)
            assert not any(w['code']=='ocr_unavailable' for w in doc['warnings']),doc['warnings'];docs[mode]=doc;seconds[mode]=time.perf_counter()-start
        boxes=[[r['bbox'] for r in docs[m]['ocr']['lines']] for m in modes];assert boxes[0]==boxes[1]==boxes[2]
        record=dict(j,order=order,seconds=seconds,documents={m:'pipeline-smoke/'+docs[m]['session_id']+'.json' for m in modes},processed={m:'pipeline-smoke/'+docs[m]['session_id']+'.processed.jpg' for m in modes},boxes=len(boxes[0]),routes={m:docs[m]['ocr']['metadata']['route_counts'] for m in modes},Text_elements={m:sum(e.get('source')=='paddleocrvl16routed' for e in docs[m]['elements']) for m in modes},relations={m:len(docs[m]['relations']) for m in modes},bbox_mapping_identical=True)
        assert all(n==len(boxes[0]) for n in record['Text_elements'].values());records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    save('pipeline-smoke.json',records)
if __name__=='__main__':main()
