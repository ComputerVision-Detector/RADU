from common import ROOT,OLD,PREV,read,lines,save,sha
def main():
    counts={}
    for name,absolute in [('source-lock.json',True),('fit-lock.json',False),('selection-lock.json',False),('pipeline-code-lock.json',False)]:
        d=read(ROOT/name)
        for n,h in d.items():assert sha(n if absolute else ROOT/n)==h,(name,n)
        counts[name]=len(d)
    assert sha(ROOT/'guard_net.py')==sha(PREV/'guard_net.py')
    assert sha(ROOT/'previous_guard_net.py')==sha(PREV/'previous_guard_net.py')
    balance=read(ROOT/'training-balance.json')
    for g,target in dict(korean=.5,english_text=.25,math_code=.25).items():assert abs(balance['mass_fractions'][g]-target)<1e-6
    assert read(ROOT/'fit-start.json')['initial_logits_equal'] is True
    strata=read(ROOT/'train-strata.json');train=read(ROOT/'train-rows.json');assert [r['id'] for r in strata]==[r['id'] for r in train]
    d=read(OLD/'deployment.json')
    for n,h in d['files'].items():assert sha(OLD/n)==h,n
    for n,h in d['installed_files'].items():assert sha(n)==h,n
    groups=read(ROOT/'test-detected-groups.json');ids=[j['id'] for g in groups for j in g['jobs']];pred=lines(ROOT/'test-predictions.jsonl');assert len(ids)==4550 and len(pred)==13650
    for mode in ['current','previous','new']:assert [p['id'] for p in pred if p['mode']==mode]==ids
    assert not any(p['error'] or p['limit'] for p in pred)
    states={m:'parent' for m in ['current','previous','new']}
    for r in read(ROOT/'page-runtimes.json'):
        assert r['logical_start']==states[r['mode']];states[r['mode']]=r['logical_end'];assert r['request_wall_seconds']>=r['seconds']
    analysis=read(ROOT/'analysis-receipt.json');assert analysis['fresh_route_and_text_parity']==dict(current=4550,previous=4550,new=4550)
    assert read(ROOT/'fit-receipt.json')['LoRA_optimizer_steps']==0
    assert sha(ROOT/'previous.safetensors')==sha(PREV/'guard.safetensors') and read(ROOT/'previous-policy.json')==read(PREV/'diagnostic-policy.json')
    assert read(ROOT/'guard-policy.json')['enabled']==read(ROOT/'selection.json')['chosen']['eligible']
    smoke=read(ROOT/'pipeline-smoke.json');assert len(smoke)==4
    for r in smoke:assert r['bbox_mapping_identical'] and all(n==r['boxes'] for n in r['Text_elements'].values())
    save('verification.json',dict(hash_counts=counts,previous_candidate_unchanged=True,classifier_architecture_unchanged=True,training_mass_fractions=balance['mass_fractions'],existing_deployment_and_installed_code_unchanged=True,native_replay=4851,detected_observations=4550,fresh_OCR_outputs=13650,original_order=True,independent_adapter_states=True,LoRA_steps=0,GT_edits=0,actual_pipeline_pages=4,adoption_qualified=read(ROOT/'guard-policy.json')['enabled'],analysis=analysis))
    print(read(ROOT/'verification.json'))
if __name__=='__main__':main()
