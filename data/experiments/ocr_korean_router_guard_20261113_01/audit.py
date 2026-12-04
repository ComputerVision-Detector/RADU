import collections,json,shutil
from common import ROOT,OLD,MIX,read,save,sha,module
from protocol import training_label
def main():
    assert not (ROOT/'source-lock.json').exists();source=read(OLD/'source-lock.json');d=read(OLD/'deployment.json')
    source.update(d['installed_files'])
    for n,h in source.items():assert sha(n)==h,n
    for n in ['deployment.json','binding.json','policy.json','classifier.json','selection-lock.json','source-lock.json','validation-cache.json','test-cache.json',
        'epoch-2-validation.jsonl','test-native-predictions.jsonl','test-benchmark-predictions.jsonl','test-counterfactual-predictions.jsonl','validation-rows.json','test-rows.json','validation-scores.json','test-scores.json']:
        source[str(OLD/n)]=sha(OLD/n)
    source[str(MIX/'train-rows.json')]=sha(MIX/'train-rows.json');training=read(MIX/'train-rows.json');counts=collections.Counter()
    for r in training:
        r['korean_label']=training_label(r);counts[r['domain']+'|'+str(r['korean_label'])]+=1;assert sha(r['image'])==r['crop_sha256']
    assert len(training)==11875 and sum(r['domain']=='mixed' for r in training)==1955
    save('train-rows.json',training);evalmodule=module('frozen_scoring',OLD/'evaluate.py')
    for phase in ['validation','test']:
        rows=read(OLD/(phase+'-rows.json'));assert not {r['source_sha256'] for r in training}&{r['source_sha256'] for r in rows}
        save(phase+'-rows.json',rows);cache=evalmodule.cache(phase)
        for r in rows:
            for expert in ['parent','diagram']:assert r['crop_sha256'] in cache[expert]
        save(phase+'-cache.json',cache)
        for suffix in ['runtime-jobs.jsonl','scores.json']:shutil.copyfile(OLD/(phase+'-'+suffix),ROOT/(phase+'-'+suffix))
    for n in ['binding.json','classifier.json','policy.json','test-detected-groups.json']:shutil.copyfile(OLD/n,ROOT/n)
    save('source-lock.json',source)
    save('audit.json',dict(classifier_training_rows=len(training),old_labeled_train_rows=1955,derived_labels=dict(counts),old_train_held=386,GT_edits=0,LoRA_steps=0,
        positive='GT contains Hangul/Jamo, including mixed language',NA_scope='No claim about Korean absence or routing correctness on reference=None crops; retain all in processing and failure/time denominators',
        retention='(parentCER-newCER)/(parentCER-currentCER) per public stratum; if gain<=0 retention N/A and require newCER<=currentCER',
        experts_frozen=read(ROOT/'binding.json')))
    save('fit-lock.json',{n:sha(ROOT/n) for n in ['PLAN.md','protocol.py','guard_net.py','fit.py','audit.py','common.py','source-lock.json','train-rows.json','validation-rows.json','test-rows.json','binding.json','classifier.json','policy.json']})
    print(json.dumps(read(ROOT/'audit.json'),ensure_ascii=False))
if __name__=='__main__':main()
