"""All fixed observations, actual routing parity, independent CER and language subsets."""
import collections,json,re,time,unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from common import ROOT,OLD,MIX,read,save,lines,module
from protocol import korean_label,protect,retained_gain
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s)).strip()
def dp(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(current[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=current
    return row[-1]
def score(ref,text):
    if ref is None:return None
    a,b=norm(ref),norm(text);err=Levenshtein.distance(a,b);assert dp(a,b)==err
    return dict(errors=err,chars=len(a),exact=a==b,no_space_errors=Levenshtein.distance(a.replace(' ',''),b.replace(' ','')),no_space_chars=len(a.replace(' ','')))
def summaries(cases):
    groups={}
    for scope in ['native','detected']:
        for domain in ['mixed','fc_a','hdbpmn']:
            allrows=[r for r in cases if r['scope']==scope and r['domain']==domain]
            if not allrows:continue
            for tier in ['all','clean','risk']:
                raw=[r for r in allrows if tier=='all' or r['scope_clean']==(tier=='clean')];rs=[r for r in raw if r['reference'] is not None];den=sum(r['scores']['parent']['chars'] for r in rs);methods={}
                for method in ['parent','current','candidate']:
                    err=sum(r['scores'][method]['errors'] for r in rs);ns=sum(r['scores'][method]['no_space_chars'] for r in rs)
                    methods[method]=dict(errors=err,chars=den,cer=err/den if den else None,exact=sum(r['scores'][method]['exact'] for r in rs),
                        no_space_cer=sum(r['scores'][method]['no_space_errors'] for r in rs)/ns if ns else None)
                language={}
                for label,pool in [('Hangul_including_mixed',[r for r in rs if korean_label(r['reference'])]),('Hangul_no_Latin',[r for r in rs if korean_label(r['reference']) and not re.search('[A-Za-z]',r['reference'])])]:
                    d=sum(r['scores']['parent']['chars'] for r in pool);language[label]=dict(cases=len(pool),chars=d,current_diagram=sum(r['expert_current']=='diagram' for r in pool),candidate_diagram=sum(r['expert_candidate']=='diagram' for r in pool),
                        errors={m:sum(r['scores'][m]['errors'] for r in pool) for m in ['parent','current','candidate']})
                groups[scope+'|'+domain+'|'+tier]=dict(inputs=len(raw),valid=len(rs),NA=len(raw)-len(rs),methods=methods,language=language,protected=sum(r['expert_current']!=r['expert_candidate'] for r in raw))
    return groups
def main():
    start=time.perf_counter();router=module('fixed_router',OLD/'router.py');policy=read(ROOT/'policy.json');guardpolicy=read(ROOT/'diagnostic-policy.json');quality={};math={};parity=0;probdelta=0.;allcases=[]
    fresh={(r['mode'],r['id']):r for r in lines(ROOT/'test-predictions.jsonl')}
    for phase in ['validation','test']:
        rows=read(ROOT/(phase+'-rows.json'));cache=read(ROOT/(phase+'-cache.json'));oldscore={r['key']:r for r in read(ROOT/(phase+'-scores.json'))};kscore={r['id']:r['score'] for r in read(ROOT/(phase+'-korean-scores.json'))};cases=[]
        for r in rows:
            s=oldscore[r['key']];old=router.choose(s['score'],s['aspect'],policy,s['hangul_score']);new=protect(old,kscore[r['key']],guardpolicy['threshold']);a=cache['parent'][r['crop_sha256']];o=cache[old][r['crop_sha256']];n=cache[new][r['crop_sha256']]
            if phase=='test' and r['scope']=='detected':
                fo,fn=fresh['current',r['key']],fresh['guard',r['key']];assert fo['expert']==old and fn['expert']==new,('offline/fresh route mismatch',r['key'])
                assert fo['text']==o['text'] and fn['text']==n['text'];parity+=1
                if fn['korean_score'] is not None:probdelta=max(probdelta,abs(fn['korean_score']-kscore[r['key']]))
            texts=dict(parent=a['text'],current=o['text'],candidate=n['text']);ss={m:score(r['reference'],t) for m,t in texts.items()}
            cases.append(dict(r,phase=phase,expert_current=old,expert_candidate=new,korean_score=kscore[r['key']],texts=texts,scores=ss,
                protected=old!=new,Korean_GT=None if r['reference'] is None else bool(korean_label(r['reference'])),
                candidate_worse=ss['current'] is not None and ss['candidate']['errors']>ss['current']['errors'],candidate_better=ss['current'] is not None and ss['candidate']['errors']<ss['current']['errors']))
        quality[phase]=summaries(cases);allcases.extend(cases)
        (ROOT/(phase+'-case-results.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
        fc=[r for r in cases if r['scope']=='native' and r['domain']=='fc_a']
        for name,pool in [('formula_or_code',[r for r in fc if re.search(r'sqrt|[/^=<>]',r['reference'])]),('i_zero',[r for r in fc if re.search(r'\bi\s*=\s*0\b',r['reference'])]),('until_in_time',[r for r in fc if 'until in time' in r['reference'].lower()])]:
            d=sum(r['scores']['parent']['chars'] for r in pool);math[phase+'|'+name]=dict(cases=len(pool),chars=d,ids=[r['key'] for r in pool],methods={m:dict(errors=sum(r['scores'][m]['errors'] for r in pool),cer=sum(r['scores'][m]['errors'] for r in pool)/d if d else None,exact=sum(r['scores'][m]['exact'] for r in pool)) for m in ['parent','current','candidate']})
    pages={p['id']:p for p in read(MIX/'page-audit.json')['pages']};intervals={}
    for phase in ['validation','test']:
        for scope in ['native','detected']:
            for domain in ['mixed','fc_a','hdbpmn']:
                group=[r for r in allcases if r['phase']==phase and r['scope']==scope and r['domain']==domain and r['reference'] is not None]
                if not group:continue
                clusters=collections.defaultdict(lambda:np.zeros(2))
                for r in group:
                    p=pages[r['page_id']];key=p['groups'][0] if p['groups'] else r['page_id'];clusters[key]+=np.array([r['scores']['candidate']['errors']-r['scores']['current']['errors'],r['scores']['current']['chars']])
                a=np.array(list(clusters.values()));rng=np.random.default_rng(20261113);z=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(1);d=z[:,0]/z[:,1]
                intervals[phase+'|'+scope+'|'+domain]=dict(groups=len(a),low=float(np.quantile(d,.025)),high=float(np.quantile(d,.975)),replicates=5000,unit='public writer / Korean original page; exploratory candidate-current CER')
    save('bootstrap.json',intervals);save('quality.json',quality);save('math.json',math)
    timings=read(ROOT/'page-runtimes.json');timing={}
    for domain in ['all','mixed','fc_a','hdbpmn']:
        data=[r for r in timings if domain=='all' or r['domain']==domain];d={}
        for mode in ['current','guard']:
            a=[r for r in data if r['mode']==mode];seconds=sum(r['request_wall_seconds'] for r in a);d[mode]=dict(pages=len(a),boxes=sum(r['boxes'] for r in a),seconds=seconds,median_page=float(np.median([r['request_wall_seconds'] for r in a])),p95_page=float(np.quantile([r['request_wall_seconds'] for r in a],.95)),
                **{k:sum(r[k] for r in a) for k in ['hog_seconds','CNN_with_preprocessing_transfer_seconds','switch_seconds','generation_seconds','io_seconds','outside_restore_seconds']})
        d['ratio']=d['guard']['seconds']/d['current']['seconds'];timing[domain]=d
    save('timing.json',timing);save('analysis-receipt.json',dict(fresh_route_and_text_parity=parity,max_CNN_probability_batch_difference=probdelta,independent_DP_scores=sum(r['reference'] is not None for r in allcases)*3,LoRA_steps=0,GT_edits=0,seconds=time.perf_counter()-start))
    print(json.dumps(dict(test={k:v for k,v in quality['test'].items() if k.endswith('|all')},timing=timing['all'],parity=parity),ensure_ascii=False))
if __name__=='__main__':main()
