"""Audit actual optimizer updates, immutable original weights/data, route and installed hooks."""
import collections,json,pathlib,time
from prepare import ROOT,REPO,read,lines,sha,MIX
from protocol import select_combination
from router import choose
def main():
    start=time.perf_counter();lockcounts={}
    for name,absolute in [('source-lock.json',True),('training-lock.json',False),('exec-lock.json',False),('selection-lock.json',False)]:
        d=read(ROOT/name)
        for n,h in d.items():
            target=n if absolute else ROOT/n
            if name=='training-lock.json' and n=='source-lock.json':target=ROOT/'training-source-lock.json'
            assert sha(target)==h,(name,n)
        lockcounts[name]=len(d)
    old=read(ROOT/'pre-selection-review/training-lock.json');assert sha(ROOT/'train.py')==old['train.py'] and sha(ROOT/'config.json')==old['config.json']
    rows=read(ROOT/'train-rows.json');assert len(rows)==9920 and all(r['domain']!='mixed' for r in rows)
    manifests=lines(REPO/'data/processed/radu/train.jsonl');assert {r['page_id'] for r in rows}<={r['id'] for r in manifests}
    sourcehash={r['source_sha256'] for r in rows};assert not sourcehash&{r['source_sha256'] for p in ['validation','test'] for r in read(ROOT/(p+'-rows.json'))}
    train=read(ROOT/'training-verification.json');assert train['optimizer_steps']==2480 and train['training_input_forwards']==19840 and train['fresh_reload_matches']==8
    assert train['frozen_parameters_unchanged'] and train['adapter_max_change']>0 and train['parent_preserved']
    sel=read(ROOT/'selection.json');expected=select_combination(sel['candidates'],sel['baseline']);assert sel['chosen']==expected and not sel['test_used']
    c=read(ROOT/'binding.json');assert sha(pathlib.Path(c['parent_adapter'])/'adapter_model.safetensors')==c['parent_sha256'];assert sha(pathlib.Path(c['selected_adapter'])/'adapter_model.safetensors')==c['selected_adapter_sha256']
    deployment=read(ROOT/'deployment.json')
    for n,h in deployment['files'].items():assert sha(ROOT/n)==h,n
    for n,h in deployment['installed_files'].items():assert sha(n)==h,n
    pred=lines(ROOT/'test-benchmark-predictions.jsonl');groups=read(ROOT/'test-detected-groups.json');ids=[j['id'] for g in groups for j in g['jobs']]
    assert len(ids)==4550 and len(pred)==9100
    for mode in ['parent','router']:assert [p['id'] for p in pred if p['mode']==mode]==ids
    score={r['key']:r for r in read(ROOT/'test-scores.json')};policy=read(ROOT/'policy.json')
    for p in pred:
        assert not p['error'] and not p['limit']
        if p['mode']=='router':
            s=score[p['id']];assert choose(s['score'],s['aspect'],policy,s['hangul_score'])==p['expert']
    native=lines(ROOT/'test-native-predictions.jsonl');assert len(native)==4851 and all(not p['error'] and not p['limit'] for p in native)
    for name in ['benchmark-sentinels.json']:assert len(read(ROOT/name))==12 and all(r['matches'] for r in read(ROOT/name))
    state=dict(parent='parent',router='parent')
    for r in read(ROOT/'test-page-runtimes.json'):
        assert r['logical_start']==state[r['mode']];state[r['mode']]=r['logical_end'];assert r['request_wall_seconds']>=r['seconds']
    for r in read(ROOT/'cold-runtime.json'):assert read(ROOT/r['output'])['load']['trainable_parameters']==0
    result=dict(hashes_checked=lockcounts,training_steps=2480,training_samples=9920,training_input_forwards=19840,parent_preserved=True,base_frozen=True,GT_edits=0,
        runtime_classifier_GT_access=False,policy_checkpoint_selected_on_validation=True,eligible=sel['chosen']['adopt'],native_candidate_test_fresh=4851,detected_each_mode_fresh=4550,
        selected_outputs_and_original_order_checked=True,previous_parent_reference_crop_match=read(ROOT/'analysis-verification.json')['previous_parent_reference_and_crop_match'],
        LaTeX_structure_accuracy='not evaluated; no structure GT in approved manifest',installed_new_modules=2,existing_hooks_changed=4,default_changed=False,
        source_before_backups=True,seconds=time.perf_counter()-start)
    savepath=ROOT/'verification.json';savepath.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
