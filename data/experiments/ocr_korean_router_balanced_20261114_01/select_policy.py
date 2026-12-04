"""Bounded validation-only checkpoint/threshold selection, locked before test."""
import re,shutil,json,collections
from common import ROOT,OLD,PREV,read,save,sha,module,guard
from protocol import korean_label,protect,retained_gain,pick,stratum
from selection_scope import scope_flags
def main():
    guard();assert not (ROOT/'selection.json').exists();sc=module('frozen_scoring',OLD/'evaluate.py');router=module('frozen_router',OLD/'router.py')
    rows=read(ROOT/'validation-rows.json');cache=read(ROOT/'validation-cache.json');bp=read(ROOT/'policy.json');ss={r['key']:r for r in read(ROOT/'validation-scores.json')}
    current={r['key']:router.choose(ss[r['key']]['score'],ss[r['key']]['aspect'],bp,ss[r['key']]['hangul_score']) for r in rows};ps={r['id']:r['score'] for r in read(ROOT/'previous-validation-scores.json')};pp=read(ROOT/'previous-policy.json')
    previous={r['key']:protect(current[r['key']],ps[r['key']],pp['threshold']) for r in rows}
    def output(route):return {r['key']:cache[route[r['key']]][r['crop_sha256']] for r in rows}
    parent=sc.summarize(rows,{r['key']:cache['parent'][r['crop_sha256']] for r in rows});cm=sc.summarize(rows,output(current));pm=sc.summarize(rows,output(previous))
    assert pm==read(PREV/'selection.json')['chosen']['metrics']
    positive=[r for r in rows if r['reference'] is not None and korean_label(r['reference'])];negative=[r for r in rows if r['reference'] is not None and not korean_label(r['reference'])]
    oldfp=sum(current[r['key']]=='diagram' and previous[r['key']]=='parent' for r in negative);oldfp_by=collections.Counter(stratum(r['reference']) for r in negative if current[r['key']]=='diagram' and previous[r['key']]=='parent')
    mathrows=[r for r in rows if r['scope']=='native' and r['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',r['reference'])]
    def mathcer(out):
        scores=[sc.score(r['reference'],out[r['key']]) for r in mathrows];return sum(s['errors'] for s in scores)/sum(s['chars'] for s in scores)
    currentmath=mathcer(output(current));previousmath=mathcer(output(previous));candidates=[];groups=['native|fc_a|all','native|fc_a|clean','native|hdbpmn|all','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all']
    for epoch in [8,16,24]:
        scores={r['id']:r['score'] for r in read(ROOT/f'epoch-{epoch}-validation-scores.json')};minimum=min(scores[r['key']] for r in positive if current[r['key']]=='diagram')
        thresholds=sorted(set([.005,.01,.02,.05,.1,.2,.4,.6,.8]+[minimum*x for x in [.5,.8,1.]]))
        for threshold in thresholds:
            route={r['key']:protect(current[r['key']],scores[r['key']],threshold) for r in rows};out=output(route);metrics=sc.summarize(rows,out);escaped=sum(route[r['key']]=='diagram' for r in positive);false=sum(current[r['key']]=='diagram' and route[r['key']]=='parent' for r in negative);fp_by=collections.Counter(stratum(r['reference']) for r in negative if current[r['key']]=='diagram' and route[r['key']]=='parent');mathfp=fp_by['math_code'];english_ok=fp_by['english_text']<=oldfp_by['english_text']
            a,b,p=parent['native|mixed|all'],metrics['native|mixed|all'],pm['native|mixed|all'];korean_ok,mixed_ok=scope_flags(escaped,b,p,a);reasons=[]
            if not korean_ok:reasons.append('Korean protection/non-regression failed')
            if not mixed_ok:reasons.append('mixed-source OCR non-regression failed')
            if mathfp>oldfp_by['math_code']*.8:reasons.append('math/code false protection reduction <20%')
            if not english_ok:reasons.append('English false protection increased')
            retention={}
            for g in groups:
                p,c,n=parent[g]['cer'],cm[g]['cer'],metrics[g]['cer'];retention[g]=retained_gain(p,c,n)
                if n>c+.005 or (retention[g] is not None and retention[g]<.9) or (retention[g] is None and n>c):reasons.append('public gain/cost constraint: '+g)
            mc=mathcer(out)
            if mc>min(previousmath,currentmath+.005):reasons.append('math/code transcription budget exceeded')
            rank=sum(metrics[g]['cer'] for g in ['native|mixed|all','native|fc_a|clean','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all'])/5
            candidates.append(dict(epoch=epoch,threshold=threshold,eligible=not reasons,korean_ok=korean_ok,english_ok=english_ok,escaped=escaped,math_false_protection=mathfp,false_protection_by_stratum=dict(fp_by),previous_false_protection_by_stratum=dict(oldfp_by),false_protection=false,previous_false_protection=oldfp,negative_GT=len(negative),Korean_GT=len(positive),reasons=reasons,metrics=metrics,rank=rank,protected=sum(route[k]!=v for k,v in current.items()),public_retention=retention,math_plain_cer=mc))
    chosen=pick(candidates);shutil.copyfile(ROOT/f'epoch-{chosen["epoch"]}.safetensors',ROOT/'guard.safetensors');shutil.copyfile(ROOT/f'epoch-{chosen["epoch"]}-validation-scores.json',ROOT/'validation-korean-scores.json')
    save('selection.json',dict(chosen=chosen,candidates=candidates,parent=parent,current=cm,previous=pm,test_used=False,eligible_candidates=sum(c['eligible'] for c in candidates)))
    save('guard-policy.json',dict(enabled=chosen['eligible'],threshold=chosen['threshold'] if chosen['eligible'] else None,fallback='current router unchanged',epoch=chosen['epoch']))
    save('diagnostic-policy.json',dict(enabled=True,threshold=chosen['threshold'],epoch=chosen['epoch'],adoption_qualified=chosen['eligible'],purpose='validation-selected new candidate, fixed before test'))
    names=['PLAN.md','train-strata.json','strata-rule.json','training-balance.json','training-hardness.json','selection_scope.py','common.py','protocol.py','guard_net.py','previous_guard_net.py','fit.py','select_policy.py','worker.py','guard.safetensors','previous.safetensors','fit-receipt.json','source-lock.json','binding.json','classifier.json','policy.json','previous-policy.json','guard-policy.json','diagnostic-policy.json','selection.json']
    for phase in ['validation','test']:
        names += [phase+'-'+s for s in ['rows.json','cache.json','scores.json','runtime-jobs.jsonl']]
    names+=['previous-validation-scores.json','previous-test-scores.json','validation-korean-scores.json','test-detected-groups.json']
    save('selection-lock.json',{n:sha(ROOT/n) for n in names});print(json.dumps({k:chosen[k] for k in ['epoch','threshold','eligible','korean_ok','escaped','false_protection','previous_false_protection','math_false_protection','false_protection_by_stratum','previous_false_protection_by_stratum','reasons']},ensure_ascii=False))
if __name__=='__main__':main()
