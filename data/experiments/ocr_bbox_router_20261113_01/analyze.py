"""Post-selection independent scoring, grouped uncertainty and measured latency."""
import collections,json,pathlib,re,time,unicodedata
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
MIX=ROOT.parent/'ocr_radu_mixed_lora_20261113_01'
def read(n):
    with (ROOT/n).open() as f:return json.load(f)
def lines(n):
    with (ROOT/n).open() as f:return [json.loads(l) for l in f if l.strip()]
def save(n,v):(ROOT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s)).strip()
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
def bootstrap(rows,pages):
    clusters=collections.defaultdict(lambda:np.zeros(3))
    for r in rows:
        p=pages[r['page_id']];group=p['groups'][0] if p['groups'] else r['page_id']
        clusters[group]+=np.array([r['scores']['router']['errors']-r['scores']['parent']['errors'],r['scores']['diagram']['errors']-r['scores']['parent']['errors'],r['scores']['parent']['chars']])
    if not clusters:return None
    a=np.array(list(clusters.values()));rng=np.random.default_rng(20261113)
    z=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(axis=1)
    return dict(groups=len(a),replicates=5000,unit='public provided writer group; mixed original page; exploratory interval',
        **{m:dict(low=float(np.quantile(z[:,i]/z[:,2],.025)),high=float(np.quantile(z[:,i]/z[:,2],.975))) for i,m in enumerate(['router','diagram'])})
def quality(phase,pages):
    cases=lines(phase+'-case-results.jsonl');groups={};checked=0
    for r in cases:
        if r['reference'] is None:continue
        ref=norm(r['reference'])
        for m,t in r['texts'].items():
            s=r['scores'][m];assert s['errors']==distance(ref,norm(t));assert s['no_space_errors']==distance(ref.replace(' ',''),norm(t).replace(' ',''));checked+=1
    for scope in ['native','detected']:
        for domain in ['mixed','fc_a','hdbpmn']:
            rs=[r for r in cases if r['scope']==scope and r['domain']==domain]
            if not rs:continue
            for tier in ['all','clean','risk']:
                allrows=[r for r in rs if tier=='all' or r['scope_clean']==(tier=='clean')];valid=[r for r in allrows if r['reference'] is not None]
                g=dict(inputs=len(allrows),valid=len(valid),CER_NA=len(allrows)-len(valid),methods={})
                for m in ['parent','diagram','router']:
                    den=sum(r['scores'][m]['chars'] for r in valid);ns=sum(len(norm(r['reference']).replace(' ','')) for r in valid)
                    err=sum(r['scores'][m]['errors'] for r in valid);nerr=sum(r['scores'][m]['no_space_errors'] for r in valid)
                    g['methods'][m]=dict(chars=den,errors=err,cer=err/den if den else None,no_space_chars=ns,no_space_errors=nerr,no_space_cer=nerr/ns if ns else None,
                        exact=sum(r['scores'][m]['exact'] for r in valid),improved=sum(r['scores'][m]['errors']<r['scores']['parent']['errors'] for r in valid),regressed=sum(r['scores'][m]['errors']>r['scores']['parent']['errors'] for r in valid))
                    old=read(phase+'-evaluation.json')['metrics'][m][scope+'|'+domain+'|'+tier]
                    assert (err,den,g['methods'][m]['exact'])==(old['errors'],old['chars'],old['exact'])
                g['delta_CER_bootstrap']=bootstrap(valid,pages)
                unequal=[r for r in valid if r['scores']['parent']['errors']!=r['scores']['diagram']['errors']]
                g['choice']=dict(diagram=sum(r['expert']=='diagram' for r in allrows),parent=sum(r['expert']=='parent' for r in allrows),
                    unequal_experts=len(unequal),harm=sum(r['routing_harm'] for r in unequal),missed_gain=sum(r['missed_gain'] for r in valid),harmful_diagram=sum(r['harmful_diagram'] for r in valid),
                    oracle_errors=sum(min(r['scores']['parent']['errors'],r['scores']['diagram']['errors']) for r in valid),
                    source_proxy_correct=sum((r['expert']=='diagram')==(domain!='mixed') for r in allrows))
                groups[scope+'|'+domain+'|'+tier]=g
    policy=read('policy.json');reasons=collections.Counter()
    for r in cases:
        # Overlapping safety reasons are deliberately not summed as disjoint classes.
        reasons['inputs']+=1;reasons['parent']+=r['expert']=='parent';reasons['diagram']+=r['expert']=='diagram'
        reasons['low_source_score']+=r['probability']<policy['threshold'];reasons['hangul_suspected']+=r['hangul_score']>policy['max_hangul']
        reasons['too_wide']+=(r['bbox'][2]-r['bbox'][0])/max(1,r['bbox'][3]-r['bbox'][1])>policy['max_aspect'] if policy['max_aspect'] is not None else False
    return dict(groups=groups,independent_DP_scores=checked,fallback_reasons_overlapping=dict(reasons))
def latency():
    rows=read('test-page-runtimes.json');result={}
    for d in ['all','mixed','fc_a','hdbpmn']:
        rs=[r for r in rows if d=='all' or r['domain']==d];modes={}
        for m in ['parent','router']:
            a=[r for r in rs if r['mode']==m];secs=np.array([r['request_wall_seconds'] for r in a]);boxes=sum(r['boxes'] for r in a)
            modes[m]=dict(pages=len(a),boxes=boxes,total_seconds=float(secs.sum()),seconds_per_bbox=float(secs.sum()/boxes),median_page_seconds=float(np.median(secs)),p95_page_seconds=float(np.quantile(secs,.95)),
                **{k:sum(r[k] for r in a) for k in ['classifier_seconds','switch_seconds','generation_seconds','hash_seconds','io_seconds','outside_restore_seconds']})
        paired={}
        for r in rs:paired.setdefault(r['page_id'],{})[r['mode']]=r['request_wall_seconds']
        deltas=np.array([v['router']-v['parent'] for v in paired.values()]);rng=np.random.default_rng(20261113)
        z=deltas[rng.integers(0,len(deltas),size=(5000,len(deltas)))].mean(axis=1)
        result[d]=dict(modes=modes,total_ratio=modes['router']['total_seconds']/modes['parent']['total_seconds'],
            paired_page_delta_mean=float(deltas.mean()),paired_page_delta_median=float(np.median(deltas)),paired_page_bootstrap95=[float(np.quantile(z,.025)),float(np.quantile(z,.975))])
    cold=read('cold-runtime.json');c={}
    for m in ['parent','router']:
        a=[r for r in cold if r['mode']==m];c[m]=dict(pages=len(a),boxes=sum(r['boxes'] for r in a),process_wall_total=sum(r['process_wall_seconds'] for r in a),
            process_wall_median=float(np.median([r['process_wall_seconds'] for r in a])),load_total=sum(r['load']['seconds'] for r in a),
            peak_allocated=max(read(r['output'])['resource']['peak_allocated'] for r in a))
    return dict(hot=result,cold=c,scope='Fixed detected crops: decode/hash/classifier/adapter switch/generation/serialize+write+flush; no detector, web queue/network or page rendering. Same base resident for hot parent/router. Cold parent loads one adapter; cold router two. Filesystem caches not purged.')
def formula():
    cases=read('formula-cases.json');pred={(r['id'],r['prompt']):r for r in lines('formula-predictions.jsonl')};out=[];groups={}
    for r in cases:
        a=pred[r['key'],'OCR:'];b=pred[r['key'],'Formula Recognition:'];ref=norm(r['reference'])
        out.append(dict(r,texts=dict(ocr=a['text'],formula=b['text']),limits=dict(ocr=a['limit'],formula=b['limit']),failures=dict(ocr=a['error'],formula=b['error']),
            seconds=dict(ocr=a['seconds'],formula=b['seconds']),diagnostic_errors=dict(ocr=distance(ref,norm(a['text'])),formula=distance(ref,norm(b['text'])))))
    for phase in ['validation','test']:
        for kind in sorted({r['formula_stratum'] for r in out}):
            rs=[r for r in out if r['phase']==phase and r['formula_stratum']==kind]
            if not rs:continue
            den=sum(len(norm(r['reference'])) for r in rs)
            groups[phase+'|'+kind]=dict(cases=len(rs),chars=den,**{m:dict(plain_GT_diagnostic_CER=sum(r['diagnostic_errors'][m] for r in rs)/den,
                exact=sum(norm(r['texts'][m])==norm(r['reference']) for r in rs),limits=sum(r['limits'][m] for r in rs),failures=sum(bool(r['failures'][m]) for r in rs),seconds=sum(r['seconds'][m] for r in rs)) for m in ['ocr','formula']})
    (ROOT/'formula-case-results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
    return dict(groups=groups,cases=len(out),model='frozen base without LoRA',structural_math_accuracy=None,
        caveat='Candidate labels include program text; no LaTeX or structure GT. Plain GT CER is a format-sensitive diagnostic, not formula accuracy. Prompt and token cap both differ; no prompt-only causal claim. Fixed low pixel budget, not official maximum-quality benchmark.')
def main():
    start=time.perf_counter();pages={p['id']:p for p in json.load((MIX/'page-audit.json').open())['pages']}
    q={p:quality(p,pages) for p in ['validation','test']};save('paired-analysis.json',q);save('timing-analysis.json',latency());save('formula-analysis.json',formula())
    save('analysis-verification.json',dict(independent_DP_scores=sum(v['independent_DP_scores'] for v in q.values()),seconds=time.perf_counter()-start,selection_changed=False))
    print(json.dumps(read('analysis-verification.json')))
if __name__=='__main__':main()
