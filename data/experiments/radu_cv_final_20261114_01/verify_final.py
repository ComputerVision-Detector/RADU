import hashlib,json,pathlib,re,subprocess,urllib.request,sys
ROOT=pathlib.Path('/home/data/radu_cv_final_20261114_01');REPO=pathlib.Path('/home/user/Desktop/RADU')
sys.path.insert(0,str(REPO))
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    protected=read(ROOT/'preservation-before.json')
    for p,h in protected.items():assert sha(p)==h,('protected file changed',p)
    before=read(ROOT/'server-before-hashes.json');changed={p for p,h in before.items() if sha(REPO/p)!=h};expected={'src/cv/ocr_dual_route_worker.py','src/web/frontend/index.html','src/web/frontend/app.js'};assert changed==expected,changed
    from src.cv.ocr_dual_route_worker import verify_deployment,FROZEN_DEPLOYMENT_SHA256
    deployment=REPO/'data/experiments/ocr_radu_dual_route_20261113_01';v=verify_deployment(REPO,deployment);assert v['verification_release']=='radu-cv-final-2026-11-14'
    assert sha(deployment/'deployment.json')==FROZEN_DEPLOYMENT_SHA256
    e2e=read(ROOT/'web-e2e.json');assert len(e2e['records'])==4 and all(e2e['checks'].values()) and not e2e['JS_errors']
    assert sum(r['boxes'] for r in e2e['records'])==206
    for kind in ['korean','english_diagram']:
        rows=[r for r in e2e['records'] if r['kind']==kind];assert {r['mode'] for r in rows}=={'auto','korean'}
        a,b=[read(ROOT/r['document']) for r in rows];assert [x['bbox'] for x in a['ocr']['lines']]==[x['bbox'] for x in b['ocr']['lines']]
        for row,doc in zip(rows,[a,b]):
            assert row['saved_and_reopened'] and row['http_status']==200
            meta=doc['ocr']['metadata'];assert meta['adapter_sha256']==v['parent_sha256']
            if row['mode']=='auto':
                assert meta['english_adapter_sha256']==v['candidate_sha256'];assert meta['release_binding_sha256']==sha(REPO/'configs/ocr_cv_final.lock.json')
            else:
                assert meta['binding_sha256']==sha(REPO/'configs/ocr_lora_backend.lock.json');assert not any(x.get('ocr_route')=='diagram' for x in doc['ocr']['lines'])
    counts={}
    for name,count in [('modes-green',6),('lora-tests',13),('analysis-tests',6)]:
        log=(ROOT/(name+'.log')).read_text();assert re.search(r'Ran '+str(count)+r' tests in .+\n\nOK',log) and 'FAILED (' not in log;counts[name]=count
    upload=(ROOT/'upload-tests.log').read_text();baseline=(ROOT/'baseline-heif-check.log').read_text();assert 'HEIF decoder dependency is not installed' in upload and 'Same HEIF dependency failure reproduced' in baseline
    with urllib.request.urlopen('http://100.116.246.125:8860/api/health',timeout=5) as f:assert read_response(f)['status']=='ok'
    result=dict(protected_files=len(protected),original_LoRAs_GT_inputs_and_diagnostic_artifacts_unchanged=True,canonical_changed_existing_files=sorted(changed),original_deployment_unchanged=True,release= v['verification_release'],release_binding_sha256=sha(REPO/'configs/ocr_cv_final.lock.json'),web_E2E_conditions=4,OCR_regions=206,route_and_crop_order_preserved=True,saved_and_reopened=True,Python_tests_passed=counts,known_preexisting_failure='HEIF decoder dependency missing; reproduced with original backend',LoRA_optimizer_steps=0,GT_edits=0,health='ok',GPU_state=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True))
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
def read_response(f):return json.load(f)
if __name__=='__main__':main()
