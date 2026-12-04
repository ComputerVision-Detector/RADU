"""Choose new checkpoint+policy on validation only; no failed policy is enabled."""
import itertools,json,numpy as np
from prepare import ROOT,read,save,sha,lines
from evaluate import summarize,qualifies
from protocol import select_combination
from router import choose
def main():
    assert not (ROOT/'selection.json').exists();r=read(ROOT/'training-verification.json');assert r['optimizer_steps']==2480 and r['frozen_parameters_unchanged'] and r['parent_preserved']
    rows=read(ROOT/'validation-rows.json');scores={s['key']:s for s in read(ROOT/'validation-scores.json')};parent=read(ROOT/'validation-cache.json')['parent']
    baseline=summarize(rows,{r['key']:parent[r['crop_sha256']] for r in rows});candidates=[];cache={}
    for epoch in [1,2]:
        pred=lines(ROOT/f'epoch-{epoch}-validation.jsonl');assert len(pred)==len(rows)
        diagram={}
        for r in pred:
            if r['crop_sha256'] in diagram:assert r['text']==diagram[r['crop_sha256']]['text']
            diagram[r['crop_sha256']]=r
        cache[epoch]=diagram
        for threshold,aspect,h in itertools.product([.5,.75,.9,.97,.995],[12,None],[.01,.05,.2]):
            policy=dict(threshold=threshold,max_aspect=aspect,max_hangul=h,enabled=True);outputs={};count=0
            for row in rows:
                s=scores[row['key']];expert=choose(s['score'],s['aspect'],policy,s['hangul_score']);count+=expert=='diagram'
                outputs[row['key']]=(diagram if expert=='diagram' else parent)[row['crop_sha256']]
            metrics=summarize(rows,outputs);groups=['native|mixed|all','native|fc_a|clean','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all']
            rank=float(np.mean([metrics[g]['cer'] for g in groups]));candidates.append(dict(epoch=epoch,policy=policy,rank=rank,rank_mean=rank,diagram_choices=count,eligible=qualifies(baseline,metrics),metrics=metrics))
    chosen=select_combination(candidates,baseline);epoch=chosen['epoch'];save('selection.json',dict(chosen=chosen,candidates=candidates,test_used=False,baseline=baseline))
    save('validation-selection.json',dict(chosen=chosen,candidates=[c for c in candidates if c['epoch']==epoch],baseline=baseline,qualified_for_adoption=chosen['adopt'],test_used=False))
    save('policy.json',chosen['policy']);save('validation-cache.json',dict(parent=parent,diagram=cache[epoch]))
    (ROOT/'validation-missing-predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in lines(ROOT/f'epoch-{epoch}-validation.jsonl')))
    binding=read(ROOT/'binding.json');rec=read(ROOT/f'epoch-{epoch}-training.json');binding.update(selected_adapter=rec['checkpoint'],selected_adapter_sha256=rec['adapter_sha256'],selected_on='new public-only continuation checkpoint+policy validation only',adoption_validation_pass=chosen['adopt']);save('binding.json',binding)
    source=read(ROOT/'source-lock.json')
    for n in ['adapter_config.json','adapter_model.safetensors']:
        p=ROOT/f'epoch-{epoch}-adapter'/n;source[str(p)]=sha(p)
    save('source-lock.json',source)
    frozen=['PLAN.md','protocol.py','router.py','worker.py','evaluate.py','prepare.py','train.py','choose_model.py','classifier.json','binding.json','source-lock.json',
        'validation-rows.json','test-rows.json','validation-cache.json','test-cache.json','validation-scores.json','validation-runtime-jobs.jsonl','test-runtime-jobs.jsonl','test-detected-groups.json','test-missing-jobs.jsonl']
    save('exec-lock.json',{n:sha(ROOT/n) for n in frozen})
    selected=frozen+['selection.json','validation-selection.json','policy.json','training-verification.json','validation-missing-predictions.jsonl']
    save('selection-lock.json',{n:sha(ROOT/n) for n in selected})
    print(json.dumps(dict(epoch=epoch,policy=chosen['policy'],adopt=chosen['adopt'],eligible_combinations=sum(c['eligible'] for c in candidates),metrics={g:m['cer'] for g,m in chosen['metrics'].items() if g.endswith('|all')})),flush=True)
if __name__=='__main__':main()
