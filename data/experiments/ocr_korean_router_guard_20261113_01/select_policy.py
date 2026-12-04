"""Validation-only threshold selection; test files are never read here."""
import json
from common import ROOT,OLD,read,save,sha,module,guard
from protocol import korean_label,protect,retained_gain
def main():
    guard();assert not (ROOT/'selection.json').exists();sc=module('old_scoring',OLD/'evaluate.py');router=module('old_router',OLD/'router.py')
    rows=read(ROOT/'validation-rows.json');cache=read(ROOT/'validation-cache.json');basepolicy=read(ROOT/'policy.json');old={r['key']:r for r in read(ROOT/'validation-scores.json')};new={r['id']:r['score'] for r in read(ROOT/'validation-korean-scores.json')}
    choices={r['key']:router.choose(old[r['key']]['score'],old[r['key']]['aspect'],basepolicy,old[r['key']]['hangul_score']) for r in rows}
    parent=sc.summarize(rows,{r['key']:cache['parent'][r['crop_sha256']] for r in rows});current=sc.summarize(rows,{r['key']:cache[choices[r['key']]][r['crop_sha256']] for r in rows})
    candidates=[];groups=['native|fc_a|all','native|fc_a|clean','native|hdbpmn|all','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all']
    mathrows=[r for r in rows if r['scope']=='native' and r['domain']=='fc_a' and __import__('re').search(r'sqrt|[/^=<>]',r['reference'])]
    def mathcer(output):
        ss=[sc.score(r['reference'],output[r['key']]) for r in mathrows];return sum(s['errors'] for s in ss)/sum(s['chars'] for s in ss)
    oldoutput={r['key']:cache[choices[r['key']]][r['crop_sha256']] for r in rows};oldmath=mathcer(oldoutput)
    positive_scores=[new[r['key']] for r in rows if r['reference'] is not None and korean_label(r['reference']) and choices[r['key']]=='diagram']
    conservative=min(positive_scores)*.5
    for threshold in [.005,.01,.02,.05,.1,.2,.4,conservative]:
        route={r['key']:protect(choices[r['key']],new[r['key']],threshold) for r in rows};output={r['key']:cache[route[r['key']]][r['crop_sha256']] for r in rows};metrics=sc.summarize(rows,output)
        positives=[r for r in rows if r['reference'] is not None and korean_label(r['reference'])];escaped=sum(route[r['key']]=='diagram' for r in positives);reasons=[]
        if escaped:reasons.append('Korean GT routed to diagram')
        a,b=parent['native|mixed|all'],metrics['native|mixed|all']
        if b['errors']>a['errors'] or b['korean_errors']>a['korean_errors'] or b['exact']<a['exact']:reasons.append('Korean/mixed OCR non-regression failed')
        retention={}
        for g in groups:
            p,c,n=parent[g]['cer'],current[g]['cer'],metrics[g]['cer'];retention[g]=retained_gain(p,c,n)
            if n>c+.005 or (retention[g] is not None and retention[g]<.9) or (retention[g] is None and n>c):reasons.append('public gain/cost constraint: '+g)
        mc=mathcer(output)
        if mc>oldmath+.005:reasons.append('math/code plain transcription budget exceeded')
        rank=sum(metrics[g]['cer'] for g in ['native|mixed|all','native|fc_a|clean','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all'])/5
        candidates.append(dict(threshold=threshold,eligible=not reasons,reasons=reasons,metrics=metrics,rank=rank,protected=sum(route[k]!=v for k,v in choices.items()),Korean_GT_positive=len(positives),Korean_routed_to_diagram=escaped,public_retention=retention,math_plain_cer=mc))
    eligible=[c for c in candidates if c['eligible']];chosen=min(eligible,key=lambda c:(c['rank'],c['protected'])) if eligible else dict(threshold=None,eligible=False,metrics=current,protected=0,reasons=['no threshold passed; preserve current router'])
    diagnostic=min(eligible or candidates,key=lambda c:(c['rank'],c['protected']))
    save('selection.json',dict(chosen=chosen,diagnostic=diagnostic,candidates=candidates,parent=parent,current=current,test_used=False,existing_policy=basepolicy))
    save('guard-policy.json',dict(threshold=chosen['threshold'],enabled=bool(eligible),fallback='current router unchanged',fit_epoch=12))
    save('diagnostic-policy.json',dict(threshold=diagnostic['threshold'],enabled=True,adoption_qualified=bool(eligible),purpose='locked validation-selected diagnostic candidate; operational guard policy remains separate'))
    names=['PLAN.md','CALIBRATION_REVISION.md','common.py','protocol.py','guard_net.py','fit.py','select_policy.py','worker.py','guard.safetensors','fit-receipt.json','source-lock.json','binding.json','classifier.json','policy.json',
        'validation-rows.json','test-rows.json','validation-cache.json','test-cache.json','validation-korean-scores.json','validation-scores.json','test-scores.json','selection.json','guard-policy.json','diagnostic-policy.json']
    save('selection-lock.json',{n:sha(ROOT/n) for n in names});print(json.dumps(dict(threshold=chosen['threshold'],adopt=bool(eligible),eligible_thresholds=len(eligible),candidates=[dict(threshold=c['threshold'],eligible=c['eligible'],Korean_escape=c['Korean_routed_to_diagram'],protected=c['protected'],reasons=c['reasons']) for c in candidates]),ensure_ascii=False))
if __name__=='__main__':main()
