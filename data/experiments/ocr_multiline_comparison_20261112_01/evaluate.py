"""Paired fixed-scope evaluation and validation-only selection; no model execution."""
import argparse
import hashlib
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from multiline import normalize,word_presence

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'
sys.path.insert(0,str(SOURCE))
from diagnostic import metrics


def read(name):return json.loads((ROOT/name).read_text())
def save(name,value):(ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bootstrap(rows,method):
    pages=defaultdict(lambda:[0,0])
    for row in rows:
        pages[row['page_id']][0]+=row['scores'][method]['errors']-row['scores']['A']['errors']
        pages[row['page_id']][1]+=row['scores']['A']['reference_chars']
    if not pages:return None
    values=np.array(list(pages.values()),dtype=float)
    rng=np.random.default_rng(20261112);indices=rng.integers(0,len(values),size=(5000,len(values)))
    sums=values[indices].sum(axis=1);deltas=sums[:,0]/sums[:,1]
    return dict(low=float(np.quantile(deltas,.025)),high=float(np.quantile(deltas,.975)),
                pages=len(pages),resamples=5000,seed=20261112,
                meaning='paired page-cluster bootstrap; exploratory reused test, not writer-independent generalization')


def summarize(rows):
    den=sum(row['scores']['A']['reference_chars'] for row in rows)
    result=dict(cases=len(rows),reference_chars=den,pages=len({r['page_id'] for r in rows}))
    for method in ['A','B','C']:
        errors=sum(r['scores'][method]['errors'] for r in rows)
        exact=sum(r['scores'][method]['exact'] for r in rows)
        result[method]=dict(errors=errors,cer=errors/den if den else None,exact=exact,
            improved=sum(r['scores'][method]['errors']<r['scores']['A']['errors'] for r in rows),
            regressed=sum(r['scores'][method]['errors']>r['scores']['A']['errors'] for r in rows),
            same_error_count=sum(r['scores'][method]['errors']==r['scores']['A']['errors'] for r in rows),
            exact_gained=sum(r['scores'][method]['exact'] and not r['scores']['A']['exact'] for r in rows),
            exact_lost=sum(not r['scores'][method]['exact'] and r['scores']['A']['exact'] for r in rows),
            failure_cases=sum(r['failures'][method] for r in rows),
            length_limit_cases=sum(r['limits'][method] for r in rows),
            delta_cer=(errors-result['A']['errors'])/den if method!='A' and den else 0)
        if method!='A':result[method]['page_bootstrap_95']=bootstrap(rows,method)
    return result


def main(phase):
    predictions=read('baseline-cache.json')
    for p in ['validation','test']:
        path=ROOT/(p+'.predictions.jsonl')
        if path.exists():
            for line in path.read_text().splitlines():
                r=json.loads(line);predictions[r['job_id']]=r
    cases=[c for c in read('cases.json') if c['phase']==phase]
    evaluated=[]
    for c in cases:
        texts={};failures={};limits={};scores={}
        for method in ['A','B','C']:
            parts=[predictions[key] for key in c['variants'][method]]
            texts[method]='\n'.join(p['text'] for p in parts)
            failures[method]=any(bool(p.get('error')) for p in parts)
            limits[method]=any(p.get('hit_generation_limit',False) for p in parts)
            scores[method]=metrics(c['evaluation_reference'],texts[method])
        evaluated.append(dict(c,texts=texts,scores=scores,failures=failures,limits=limits,
            word_presence={m:word_presence(c['word_targets'],texts[m]) for m in ['A','B','C']}))
    summary={}
    for ds in sorted({c['dataset'] for c in cases}):
        native=[r for r in evaluated if r['dataset']==ds and r['scope'] in ['gt','mixed','validation']]
        detector=[r for r in evaluated if r['dataset']==ds and r['scope'] in ['det','appdet'] and r['scores']['A'] is not None]
        groups={'native_all':native,'native_clean':[r for r in native if r['scope_clean']],
            'native_risk':[r for r in native if not r['scope_clean']],
            'native_clean_changed':[r for r in native if r['scope_clean'] and r['segmentation']['rows']>1],
            'detector_complete_single':detector,
            'detector_complete_single_changed':[r for r in detector if r['segmentation']['rows']>1]}
        summary[ds]={name:summarize(group) for name,group in groups.items()}
    word_rows=[r for r in evaluated if r['scope'] in ['det','appdet'] and len(r['word_targets'])>=2]
    word_summary={}
    for group_name,word_group in [('all',word_rows),('changed',[r for r in word_rows if r['segmentation']['rows']>1])]:
        den=sum(len(r['word_targets']) for r in word_group)
        word_summary[group_name]=dict(crops=len(word_group),reference_word_observations=den,
             methods={m:dict(found=sum(r['word_presence'][m][0] for r in word_group),
                   recall=sum(r['word_presence'][m][0] for r in word_group)/den if den else None) for m in ['A','B','C']},
             interpretation='fully included native word presence, duplicate-aware; no inferred reading order or FP precision; repeated word observations across crop variants are not independent')
    result=dict(phase=phase,groups=summary,word_presence=word_summary,
       scorable_cases=sum(r['scores']['A'] is not None for r in evaluated),
       unscorable_cases=sum(r['scores']['A'] is None for r in evaluated),
       methods={m:dict(logical_calls=sum(len(r['variants'][m]) for r in evaluated),
           changed_cases=sum(r['variants'][m]!=r['variants']['A'] for r in evaluated),
           failure_cases=sum(r['failures'][m] for r in evaluated),length_limit_cases=sum(r['limits'][m] for r in evaluated)) for m in ['A','B','C']})
    save(phase+'-evaluation.json',result)
    with (ROOT/(phase+'-case-results.jsonl')).open('w') as f:
        for r in evaluated:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    if phase=='validation':
        clean=summary['mixed']['native_clean'];eligible=[]
        for m in ['B','C']:
            improvement=clean['A']['cer']-clean[m]['cer']
            if improvement>=.005 and clean[m]['exact']>=clean['A']['exact'] and not clean[m]['failure_cases']:
                eligible.append(m)
        selected=min(eligible,key=lambda m:(clean[m]['cer'],result['methods'][m]['logical_calls'],m)) if eligible else None
        decision=dict(selected=selected,eligible=eligible,criterion='clean validation CER reduction >=0.5pp and exact nondecrease, no failures',
             validation_clean=clean,test_outputs_used=False,all_fixed_B_C_still_compared_on_test=True)
        save('validation-decision.json',decision)
        files=['PLAN.md','multiline.py','prepare.py','infer.py','evaluate.py','protocol.json','cases.json',
               'baseline-cache.json','sentinels.json','sentinel-results.json','validation.predictions.jsonl',
               'validation-decision.json','test-model-inputs.jsonl']
        save('test-lock.json',{name:sha(ROOT/name) for name in files})
        print('VALIDATION_DECISION',json.dumps(decision,ensure_ascii=False))
    else:
        selected=read('validation-decision.json')['selected'];clean=summary['mixed']['native_clean']
        passed=False;reasons=[]
        if selected is None:reasons.append('No validation candidate met the predeclared criterion')
        else:
            value=clean[selected];ci=value['page_bootstrap_95']
            if clean['A']['cer']-value['cer']<.005:reasons.append('Mixed test clean CER reduction below 0.5pp')
            if value['exact']<clean['A']['exact']:reasons.append('Mixed test clean exact-match count regressed')
            if ci is None or ci['high']>=0:reasons.append('Page-cluster bootstrap does not isolate a decrease below zero')
            if value['failure_cases']:reasons.append('Inference failures')
            passed=not reasons
        save('adoption-decision.json',dict(selected_on_validation=selected,criteria_passed=passed,reasons=reasons,
             automatic_application_change=False,test_is_exploratory_reuse=True))
        print('ADOPTION',json.dumps(read('adoption-decision.json'),ensure_ascii=False))
    print(json.dumps({'phase':phase,'groups':summary,'word_presence':word_summary,'methods':result['methods']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
