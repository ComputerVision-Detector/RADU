"""Actual HTTP/GPU verification, fixed inputs chosen before new outputs."""
from pathlib import Path
import hashlib,json,sys,time
import requests

repo=Path('/home/user/Desktop/RADU');root=Path(__file__).resolve().parent
url='http://127.0.0.1:18084';adapter='ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5'
deadline=time.monotonic()+15
while True:
    try:
        requests.get(url+'/api/health',timeout=1).raise_for_status();break
    except requests.RequestException:
        if time.monotonic()>=deadline:raise
        time.sleep(.1)
test=[json.loads(l) for l in (repo/'data/processed/radu/test.jsonl').read_text().splitlines()]
original_pages=[json.loads(l) for l in (repo/'data/processed/ocr_v2/pilot-v2/pages.jsonl').read_text().splitlines()]
chosen=[next(r for r in test if r['id']==key) for key in ['fc_a:writer10_10b','hdbpmn:ex00_writer0088','fc_a:writer10_13b']]
chosen += [dict(id=p['id'],dataset='existing_ocr_test',image=p['image'],image_sha256=p['source_sha256']) for key in ['hf-0008','hf-0013'] for p in original_pages if p['id']==key]
manifest=[{'id':p['id'],'dataset':p['dataset'],'image':p['image'],'sha256':hashlib.sha256(Path(p['image']).read_bytes()).hexdigest()} for p in chosen]
assert all(m['sha256']==p['image_sha256'] for m,p in zip(manifest,chosen))
(root/'smoke-input-lock.json').write_text(json.dumps(manifest,indent=2))
results=[]
for i,p in enumerate(chosen):
    started=time.perf_counter()
    response=requests.post(url+'/api/analyze',params={'ocr_engine':'paddleocrvl16lora','device':'gpu:0'},data=Path(p['image']).read_bytes(),headers={'Content-Type':'application/octet-stream','X-File-Name':Path(p['image']).name},timeout=930)
    doc=response.json();(root/f'smoke-{i:02d}.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2))
    record={'input':p['id'],'engine':'paddleocrvl16lora','HTTP':response.status_code,'seconds':time.perf_counter()-started}
    if response.status_code==200 and doc.get('ocr',{}).get('engine')=='paddleocrvl16lora':
        assert doc['ocr']['metadata']['adapter_sha256']==adapter
        assert all(e['bbox'][2]>e['bbox'][0] and e['bbox'][3]>e['bbox'][1] for e in doc['elements'])
        record.update(success=True,session_id=doc['session_id'],ocr_lines=len(doc['ocr']['lines']),boxes=sum(e['type']=='Box' for e in doc['elements']),warnings=doc.get('warnings',[]),processed_size=[doc['image']['width'],doc['image']['height']],original_size=[p.get('width'),p.get('height')])
    else:record.update(success=False,error=doc.get('warnings',doc))
    results.append(record);(root/'smoke-progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(json.dumps(record,ensure_ascii=False),flush=True)
    if not record['success']:raise RuntimeError('Actual backend failed; preserve and diagnose instead of retrying inputs')
for i,baseline in [(0,'paddleocrvl16'),(1,'paddleocrv6'),(3,'paddleocrvl16')]:
    session=results[i]['session_id'];saved=root/'sessions'/(session+'.json');before=saved.read_bytes()
    response=requests.post(url+'/api/sessions/'+session+'/compare-ocr',params={'baseline':baseline,'device':'gpu:0'},timeout=930)
    result=response.json();assert response.status_code==200,(response.status_code,result)
    assert saved.read_bytes()==before,'comparison changed the saved document'
    assert len({r['input_sha256'] for r in result['results']})==1
    (root/f'comparison-{i:02d}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'comparison':chosen[i]['id'],'baseline':baseline,'successful_engines':result['successful_engines'],'errors':[r.get('error') for r in result['results']]}),flush=True)
(root/'smoke-complete.json').write_text(json.dumps({'pages':results,'comparison_requests':3,'saved_documents_unchanged':True},ensure_ascii=False,indent=2))
