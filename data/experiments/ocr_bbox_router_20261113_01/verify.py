"""Post-run preservation, selected policy, actual route/order and cache parity."""
import collections,json,pathlib,shutil,subprocess,time
import numpy as np
from PIL import Image
from worker import read,lines,sha,ROOT
from router import features,probability,choose,validate_jobs
from evaluate import qualifies
def main():
    start=time.perf_counter();checks={}
    for lock,absolute in [('source-lock.json',True),('exec-lock.json',False),('selection-lock.json',False)]:
        d=read(lock)
        for n,h in d.items():assert sha(n if absolute else ROOT/n)==h,('drift',lock,n)
        checks[lock]=len(d)
    train=read('train-rows.json');val=read('validation-rows.json');test=read('test-rows.json');rows=val+test
    assert not ({r['source_sha256'] for r in train}&{r['source_sha256'] for r in rows})
    pageinfo={p['id']:p for p in json.load((ROOT.parent/'ocr_radu_mixed_lora_20261113_01/page-audit.json').open())['pages']}
    groups=[{g for r in rs for g in pageinfo[r['page_id']]['groups']} for rs in [train,val,test]]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    assert (len(train),len(val),len(test))==(11875,5506,9401)
    for phase,rs in [('validation',val),('test',test)]:
        jobs=lines(phase+'-runtime-jobs.jsonl');validate_jobs(jobs)
        assert [j['id'] for j in jobs]==[r['key'] for r in rs]
        assert len({r['key'] for r in rs})==len(rs)
        assert sum(r['reference'] is None for r in rs)==read(phase+'-evaluation.json')['metrics']['router']['whole_inputs']['CER_NA']
    policy=read('policy.json');selection=read('validation-selection.json');eligible=[c for c in selection['candidates'] if qualifies(selection['baseline'],c['metrics'])]
    assert len(selection['candidates'])==30 and selection['test_used'] is False
    expected=min(eligible or selection['candidates'],key=lambda c:(c['rank_mean'],c['diagram_choices']))
    assert policy==expected['policy'] and expected==selection['chosen'] and bool(eligible)==selection['qualified_for_adoption']
    classifier=read('classifier.json');parity=0
    for phase in ['validation','test']:
        scores={r['key']:r for r in read(phase+'-scores.json')}
        for r in read(phase+'-rows.json')[::100]:
            with Image.open(r['image']) as im:x=features(np.array(im.convert('RGB')))
            for name,head in [('score',classifier),('hangul_score',classifier['hangul_head'])]:parity=max(parity,abs(probability(x,head)-scores[r['key']][name]))
    assert parity<1e-5
    expected_groups=read('test-detected-groups.json');pred=lines('test-benchmark-predictions.jsonl');by=collections.defaultdict(list)
    for r in pred:by[r['mode']].append(r)
    expectedids=[j['id'] for g in expected_groups for j in g['jobs']]
    assert len(pred)==9100 and len(expected_groups)==183
    for m in ['parent','router']:assert [r['id'] for r in by[m]]==expectedids
    ts={r['key']:r for r in read('test-scores.json')};tr={r['key']:r for r in test};cached=read('test-cache.json');fresh=collections.defaultdict(dict)
    for n in ['test-benchmark-predictions.jsonl','test-counterfactual-predictions.jsonl']:
        for r in lines(n):
            assert not r['error'] and not r['limit']
            h=r['crop_sha256'];expert=r['expert']
            if h in cached[expert]:
                c=cached[expert][h];assert (r['text'],r['limit'],r['error'])==(c['text'],c['limit'],c['error'])
            if h in fresh[expert]:assert r['text']==fresh[expert][h]['text']
            fresh[expert][h]=r
    for r in by['router']:
        s=ts[r['id']];assert r['expert']==choose(s['score'],s['aspect'],policy,s['hangul_score'])
        assert r['crop_sha256']==tr[r['id']]['crop_sha256']
    last={'parent':'parent','router':'parent'}
    for r in read('test-page-runtimes.json'):
        assert r['logical_start']==last[r['mode']];last[r['mode']]=r['logical_end']
        assert r['request_wall_seconds']>=r['seconds'] and r['request_wall_seconds']>=r['io_seconds']
        assert not r['failures'] and not r['limits']
    for r in read('cold-runtime.json'):
        record=read(r['output']);assert not record['load']['trainable_parameters']
        for p in record['outputs']:
            expected=fresh[p['expert']][p['crop_sha256']];assert (p['text'],p['limit'],p['error'])==(expected['text'],expected['limit'],expected['error'])
    for n in ['resident-sentinels.json','resident-sentinels-refresh.json','benchmark-sentinels.json']:assert len(read(n))==12 and all(x['matches'] for x in read(n))
    bench=read('benchmark-runtime.json');formula=read('formula-runtime.json')
    assert bench['expert_parameters_unchanged'] and bench['trainable_parameters']==0 and bench['LoRA_optimizer_steps']==0
    fp=lines('formula-predictions.jsonl');assert len(fp)==2*len(read('formula-cases.json'))==92
    assert formula['calls']==92 and formula['LoRA_active'] is False and not formula['failures']
    for j in lines('formula-jobs.jsonl'):validate_jobs([j])
    assert shutil.disk_usage(ROOT).free>=8*2**30
    result=dict(source_and_execution_hashes=checks,LoRA_optimizer_steps=0,GT_edits=0,shared_app_changes=0,train_eval_source_hash_overlap=0,
        provided_writer_groups_cross_split_overlap=0,validation_policy_recomputed=True,test_used_to_select=False,RGB_probability_max_error=parity,
        fresh_paired_bbox_outputs=len(pred),original_order_preserved=True,actual_selected_outputs_equal_expert_cache=True,independent_logical_timing_state=True,
        native_test_replayed=4851,detected_test_fresh_each_mode=4550,detected_test_CER_NA=sum(r['reference'] is None for r in test if r['scope']=='detected'),resident_sentinels_matched=36,
        cold_runs=len(read('cold-runtime.json')),cold_outputs_match_hot=True,formula_calls=92,formula_structure_accuracy='N/A: no structure GT',
        independent_scoring=read('analysis-verification.json'),seconds=time.perf_counter()-start)
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
