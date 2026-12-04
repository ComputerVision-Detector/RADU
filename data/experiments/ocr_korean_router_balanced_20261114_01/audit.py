import shutil,collections
from common import ROOT,PREV,OLD,read,save,sha
from protocol import korean_label,stratum,SYMBOL_CODE
def main():
    assert not (ROOT/'source-lock.json').exists()
    source=read(PREV/'source-lock.json')
    for n,h in read(PREV/'bundle-manifest.json')['files'].items():
        assert sha(PREV/n)==h,('previous artifact drift',n);source[str(PREV/n)]=h
    for n,h in source.items():assert sha(n)==h,n
    for name in ['train-rows.json','validation-rows.json','test-rows.json','validation-cache.json','test-cache.json','validation-scores.json','test-scores.json','binding.json','classifier.json','policy.json','validation-runtime-jobs.jsonl','test-runtime-jobs.jsonl','test-detected-groups.json']:
        shutil.copyfile(PREV/name,ROOT/name)
    for name,out in [('guard.safetensors','previous.safetensors'),('diagnostic-policy.json','previous-policy.json'),('validation-korean-scores.json','previous-validation-scores.json'),('test-korean-scores.json','previous-test-scores.json')]:shutil.copyfile(PREV/name,ROOT/out)
    assert sha(ROOT/'guard_net.py')==sha(PREV/'guard_net.py')
    assert sha(ROOT/'previous_guard_net.py')==sha(PREV/'previous_guard_net.py')
    training=read(ROOT/'train-rows.json');counts=collections.Counter()
    for r in training:
        assert r['phase']=='train' and korean_label(r['text'])==r['korean_label'];assert sha(r['image'])==r['crop_sha256'];counts[r['domain']+'|'+str(r['korean_label'])]+=1
    for phase in ['validation','test']:
        rs=read(ROOT/(phase+'-rows.json'));assert not {r['source_sha256'] for r in training}&{r['source_sha256'] for r in rs};assert not {r['crop_sha256'] for r in training}&{r['crop_sha256'] for r in rs}
    assert len(training)==11875 and counts['mixed|1']==1400
    save('train-strata.json',[dict(id=r['id'],stratum=stratum(r['text']),korean_label=r['korean_label']) for r in training]);save('strata-rule.json',dict(regex=SYMBOL_CODE,priority='Hangul/Jamo first; symbols/code/no-Latin next; remaining English text',proxy_only=True,train_counts=dict(collections.Counter(stratum(r['text']) for r in training))));save('source-lock.json',source);save('audit.json',dict(training_rows=len(training),counts=dict(counts),old_labeled_train=1955,held_excluded=386,GT_edits=0,LoRA_steps=0,experts_frozen=read(ROOT/'binding.json'),previous_policy=read(ROOT/'previous-policy.json')))
    names=['PLAN.md','protocol.py','guard_net.py','previous_guard_net.py','fit.py','audit.py','common.py','source-lock.json','train-rows.json','train-strata.json','strata-rule.json','validation-rows.json','test-rows.json','binding.json','classifier.json','policy.json','previous.safetensors','previous-policy.json']
    save('fit-lock.json',{n:sha(ROOT/n) for n in names});print(read(ROOT/'audit.json'))
if __name__=='__main__':main()
