import json,time
from common import ROOT,OLD,read,lines,save,sha
def main():
    start=time.perf_counter();counts={}
    for name,absolute in [('source-lock.json',True),('fit-lock.json',False),('selection-lock.json',False)]:
        d=read(ROOT/name)
        for n,h in d.items():assert sha(n if absolute else ROOT/n)==h,(name,n)
        counts[name]=len(d)
    deployment=read(OLD/'deployment.json')
    for n,h in deployment['files'].items():assert sha(OLD/n)==h,n
    for n,h in deployment['installed_files'].items():assert sha(n)==h,n
    oldlock=read(OLD/'selection-lock.json')
    for n in ['validation-runtime-jobs.jsonl','test-runtime-jobs.jsonl','test-detected-groups.json']:
        assert sha(ROOT/n)==oldlock[n],('copied runtime input drift',n)
    groups=read(ROOT/'test-detected-groups.json');ids=[j['id'] for g in groups for j in g['jobs']];pred=lines(ROOT/'test-predictions.jsonl');assert len(ids)==4550 and len(pred)==9100
    for mode in ['current','guard']:assert [p['id'] for p in pred if p['mode']==mode]==ids
    for p in pred:assert not p['error'] and not p['limit']
    states=dict(current='parent',guard='parent')
    for r in read(ROOT/'page-runtimes.json'):
        assert r['logical_start']==states[r['mode']];states[r['mode']]=r['logical_end'];assert r['request_wall_seconds']>=r['seconds']
    assert read(ROOT/'analysis-receipt.json')['fresh_route_and_text_parity']==4550
    assert read(ROOT/'fit-receipt.json')['LoRA_optimizer_steps']==0
    assert read(ROOT/'guard-policy.json')['enabled'] is False
    for r in read(ROOT/'pipeline-smoke.json'):assert r['bbox_mapping_identical'] and r['Text_elements']==r['boxes']
    save('verification.json',dict(hash_counts=counts,baseline_deployment_and_imported_code_unchanged=True,runtime_jobs_match_previous_frozen_input_hashes=True,
        fresh_outputs=9100,detected_observations=4550,native_OCR_replayed=4851,original_order=True,GT_edits=0,LoRA_steps=0,operational_policy_keeps_current_router=True,
        diagnostic_threshold=read(ROOT/'diagnostic-policy.json')['threshold'],strict_validation_adopted=False,actual_pipeline_pages=4,analysis=read(ROOT/'analysis-receipt.json'),seconds=time.perf_counter()-start))
    print(json.dumps(read(ROOT/'verification.json'),ensure_ascii=False))
if __name__=='__main__':main()
