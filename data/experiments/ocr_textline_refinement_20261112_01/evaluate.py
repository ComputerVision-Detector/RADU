"""Validation-only selection, followed by one locked exploratory test comparison."""
import argparse,hashlib,json,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'ocr_multiline_comparison_20261112_01'
DIAGNOSTIC=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'
sys.path.insert(0,str(DIAGNOSTIC))
from diagnostic import metrics,normalize
sys.path.insert(0,str(PREVIOUS))
from multiline import word_presence


def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines() if x.strip()]
def save(name,v):(ROOT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bootstrap(items,method):
    pages=defaultdict(lambda:[0,0])
    for c in items:
        pages[c['page_id']][0]+=c['scores'][method]['errors']-c['scores']['A']['errors']
        pages[c['page_id']][1]+=c['scores']['A']['reference_chars']
    if not pages:return None
    a=np.array(list(pages.values()),dtype=float)
    rng=np.random.default_rng(20261112);sample=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(axis=1)
    d=sample[:,0]/sample[:,1]
    return dict(low=float(np.quantile(d,.025)),high=float(np.quantile(d,.975)),pages=len(pages),samples=5000)


def summarize(items,methods):
    den=sum(c['scores']['A']['reference_chars'] for c in items)
    out=dict(cases=len(items),reference_chars=den,pages=len({c['page_id'] for c in items}))
    baseline=sum(c['scores']['A']['errors'] for c in items)
    for m in methods:
        errors=sum(c['scores'][m]['errors'] for c in items)
        out[m]=dict(errors=errors,cer=errors/den if den else None,exact=sum(c['scores'][m]['exact'] for c in items),
            improved=sum(c['scores'][m]['errors']<c['scores']['A']['errors'] for c in items),
            regressed=sum(c['scores'][m]['errors']>c['scores']['A']['errors'] for c in items),
            exact_gained=sum(c['scores'][m]['exact'] and not c['scores']['A']['exact'] for c in items),
            exact_lost=sum(not c['scores'][m]['exact'] and c['scores']['A']['exact'] for c in items),
            failure_cases=sum(c['failures'][m] for c in items),length_limit_cases=sum(c['limits'][m] for c in items),
            delta_cer=(errors-baseline)/den if den else None)
        if m not in ['A','OLD_B','OLD_C']:out[m]['page_bootstrap_95']=bootstrap(items,m)
    return out


def main(phase):
    cache=read('prediction-cache.json')
    for p in ['validation','test']:
        if (ROOT/(p+'.predictions.jsonl')).exists():
            for r in rows(p+'.predictions.jsonl'):cache[r['job_id']]=r
    cases=read(phase+'-cases.json');methods=list(cases[0]['variants'])
    old={c['id']:c for c in [json.loads(x) for x in (PREVIOUS/(phase+'-case-results.jsonl')).read_text().splitlines()]}
    if phase=='test':methods+=['OLD_B','OLD_C']
    evaluated=[]
    for c in cases:
        texts={};failures={};limits={};scores={}
        for m,keys in c['variants'].items():
            parts=[cache[key] for key in keys]
            texts[m]='\n'.join(p['text'] for p in parts)
            failures[m]=any(bool(p.get('error')) for p in parts)
            limits[m]=any(p.get('hit_generation_limit',False) for p in parts)
        if phase=='test':
            for name,source in [('OLD_B','B'),('OLD_C','C')]:
                texts[name]=old[c['id']]['texts'][source];failures[name]=old[c['id']]['failures'][source];limits[name]=old[c['id']]['limits'][source]
        for m in methods:scores[m]=metrics(c['evaluation_reference'],texts[m])
        evaluated.append(dict(c,texts=texts,scores=scores,failures=failures,limits=limits,
                              word_presence={m:word_presence(c['word_targets'],texts[m]) for m in methods}))
    groups={}
    for ds in sorted({c['dataset'] for c in cases}):
        native=[c for c in evaluated if c['dataset']==ds and c['scope'] in ['gt','mixed','validation']]
        detector=[c for c in evaluated if c['dataset']==ds and c['scope'] in ['det','appdet'] and c['scores']['A'] is not None]
        clean=[c for c in native if c['scope_clean']]
        groups[ds]={name:summarize(group,methods) for name,group in {
            'native_all':native,'native_clean':clean,'native_risk':[c for c in native if not c['scope_clean']],
            'native_clean_intervened':[c for c in clean if any(v!=c['variants']['A'] for m,v in c['variants'].items() if m!='A')],
            'detector_complete_single':detector}.items()}
    wordcases=[c for c in evaluated if c['scope'] in ['det','appdet'] and len(c['word_targets'])>=2]
    denominator=sum(len(c['word_targets']) for c in wordcases)
    wordstat=dict(crops=len(wordcases),reference_word_observations=denominator,
         methods={m:dict(found=sum(c['word_presence'][m][0] for c in wordcases),
              recall=sum(c['word_presence'][m][0] for c in wordcases)/denominator if denominator else None) for m in methods})
    summary=dict(phase=phase,groups=groups,word_presence=wordstat,scorable_cases=sum(c['scores']['A'] is not None for c in evaluated),
        methods={m:dict(interventions=sum(c['variants'].get(m,c['variants']['A'])!=c['variants']['A'] for c in evaluated),
                        failures=sum(c['failures'][m] for c in evaluated),limits=sum(c['limits'][m] for c in evaluated)) for m in methods})
    save(phase+'-evaluation.json',summary)
    (ROOT/(phase+'-case-results.jsonl')).write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in evaluated))
    if phase=='validation':
        prep=read('validation-preparation.json');clean=groups['mixed']['native_clean']
        candidates=[m for m in methods if m!='A' and not clean[m]['failure_cases']]
        selected=min(candidates,key=lambda m:(clean[m]['cer'],-clean[m]['exact'],prep['logical_calls'][m],prep['candidates'][m]['scale'],m))
        setting=prep['candidates'][selected]
        qualified=clean['A']['cer']-clean[selected]['cer']>=.005 and clean[selected]['exact']>=clean['A']['exact']
        decision=dict(chosen_name=selected,chosen_new=setting,qualified_for_adoption=qualified,
                      clean_validation=clean,criterion='min CER -> max exact -> min logical calls -> lower detector scale',
                      adoption_validation_rule='CER reduction>=0.5pp and exact nondecrease',test_outputs_used=False)
        save('validation-decision.json',decision)
        save('analysis-helper-lock.json',{str(DIAGNOSTIC/'diagnostic.py'):sha(DIAGNOSTIC/'diagnostic.py'),str(PREVIOUS/'multiline.py'):sha(PREVIOUS/'multiline.py')})
        names=['PLAN.md','line_extract.py','detect_rois.py','prepare_variants.py','infer.py','evaluate.py',
               'source-lock.json','analysis-helper-lock.json','corpus-source.json','test-detector-inputs.jsonl',
               'validation-decision.json','validation-detections.jsonl','validation.predictions.jsonl']
        save('selection-lock.json',{name:sha(ROOT/name) for name in names})
        print('VALIDATION',json.dumps(decision,ensure_ascii=False))
    else:
        decision=read('validation-decision.json');g=groups['mixed']['native_clean'];ci=g['NEW']['page_bootstrap_95']
        reasons=[]
        if not decision['qualified_for_adoption']:reasons.append('Validation improvement gate not passed')
        if g['A']['cer']-g['NEW']['cer']<.005:reasons.append('Clean mixed test gain below0.5pp')
        if g['NEW']['exact']<g['A']['exact']:reasons.append('Clean mixed test exact-match count dropped')
        if ci is None or ci['high']>=0:reasons.append('Page bootstrap interval does not isolate a gain')
        if g['NEW']['failure_cases']:reasons.append('Inference failures')
        anchors={}
        for key,label in [('gt|fc_a:writer30_7|gt-95004','i=0'),('det|hdbpmn:ex07_writer0096|det-0017','until in time')]:
            c=next(c for c in evaluated if c['id']==key)
            anchors[label]=dict(case_id=key,plans=c['plans'],texts=c['texts'],word_presence=c['word_presence'],
                intervention=c['variants']['NEW']!=c['variants']['A'],
                expected_content_present=bool(re.search(r'(?<!\w)i\s*=\s*0(?!\w)',c['texts']['NEW'])) if label=='i=0' else all(re.search(r'(?<!\w)'+w+r'(?!\w)',c['texts']['NEW']) for w in ['until','in','time']))
        save('anchor-results.json',anchors)
        save('adoption-decision.json',dict(adopt=not reasons,reasons=reasons,selected_on_validation=decision['chosen_new'],
              application_changed=False,exploratory_reused_test=True,anchors_recovered={k:v['expected_content_present'] for k,v in anchors.items()}))
        print('ADOPTION',json.dumps(read('adoption-decision.json'),ensure_ascii=False))
    print('SUMMARY',json.dumps({ds:{name:{'cases':v['cases'],'characters':v['reference_chars'],'methods':{m:{k:v[m][k] for k in ['errors','cer','exact','improved','regressed']} for m in methods}} for name,v in g.items() if name in ['native_all','native_clean']} for ds,g in groups.items()},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
