"""Full fixed observations: three routes, GT-valid denominators, independent CER."""
import collections,json,re,time,unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from common import ROOT,OLD,PREV,REPO,read,save,lines,module
from protocol import korean_label,protect,stratum
METHODS=['parent','current','previous','new'];ROUTES=['current','previous','new']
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
def metrics(rs):
    den=sum(r['scores']['parent']['chars'] for r in rs);ns=sum(r['scores']['parent']['no_space_chars'] for r in rs)
    return {m:dict(errors=sum(r['scores'][m]['errors'] for r in rs),chars=den,cer=sum(r['scores'][m]['errors'] for r in rs)/den if den else None,exact=sum(r['scores'][m]['exact'] for r in rs),no_space_cer=sum(r['scores'][m]['no_space_errors'] for r in rs)/ns if ns else None) for m in METHODS}
def language(rs):
    result={}
    for label,pool in [('Hangul_including_mixed',[r for r in rs if korean_label(r['reference'])]),('Hangul_no_Latin',[r for r in rs if korean_label(r['reference']) and not re.search('[A-Za-z]',r['reference'])])]:
        result[label]=dict(cases=len(pool),chars=sum(r['scores']['parent']['chars'] for r in pool),diagram={m:sum(r['experts'][m]=='diagram' for r in pool) for m in ROUTES},methods=metrics(pool))
    negative=[r for r in rs if not korean_label(r['reference'])];eligible=[r for r in negative if r['experts']['current']=='diagram']
    result['no_Hangul_GT']=dict(cases=len(negative),eligible_current_diagram=len(eligible),false_protection={m:sum(r['experts'][m]=='parent' for r in eligible) for m in ROUTES},total_parent={m:sum(r['experts'][m]=='parent' for r in negative) for m in ROUTES},note='additional veto among current-diagram crops; current veto=0 by definition, not a full language classification rate')
    result['negative_strata']={}
    for g in ['english_text','math_code']:
        pool=[r for r in negative if stratum(r['reference'])==g];eligible_g=[r for r in pool if r['experts']['current']=='diagram']
        result['negative_strata'][g]=dict(cases=len(pool),eligible_current_diagram=len(eligible_g),false_protection={m:sum(r['experts'][m]=='parent' for r in eligible_g) for m in ROUTES})
    return result
def summaries(cases):
    groups={}
    for scope in ['native','detected']:
        for domain in ['mixed','fc_a','hdbpmn']:
            allrows=[r for r in cases if r['scope']==scope and r['domain']==domain]
            if not allrows:continue
            for tier in ['all','clean','risk']:
                raw=[r for r in allrows if tier=='all' or r['scope_clean']==(tier=='clean')];rs=[r for r in raw if r['reference'] is not None]
                groups[scope+'|'+domain+'|'+tier]=dict(inputs=len(raw),valid=len(rs),NA=len(raw)-len(rs),methods=metrics(rs),language=language(rs),protected={m:sum(r['experts'][m]!=r['experts']['current'] for r in raw) for m in ROUTES},new_worse_previous=sum(r['scores']['new']['errors']>r['scores']['previous']['errors'] for r in rs),new_better_previous=sum(r['scores']['new']['errors']<r['scores']['previous']['errors'] for r in rs))
    return groups
def main():
    start=time.perf_counter();router=module('fixed_router',OLD/'router.py');policy=read(ROOT/'policy.json');np_=read(ROOT/'diagnostic-policy.json');pp=read(ROOT/'previous-policy.json');quality={};math={};allcases=[];parity=collections.Counter();probdelta=dict(previous=0.,new=0.)
    fresh={(r['mode'],r['id']):r for r in lines(ROOT/'test-predictions.jsonl')}
    for phase in ['validation','test']:
        rows=read(ROOT/(phase+'-rows.json'));cache=read(ROOT/(phase+'-cache.json'));oldscore={r['key']:r for r in read(ROOT/(phase+'-scores.json'))};newscore={r['id']:r['score'] for r in read(ROOT/(phase+'-korean-scores.json'))};prevscore={r['id']:r['score'] for r in read(ROOT/('previous-'+phase+'-scores.json'))};oldcases={r['key']:r for r in lines(PREV/(phase+'-case-results.jsonl'))};cases=[]
        for r in rows:
            s=oldscore[r['key']];current=router.choose(s['score'],s['aspect'],policy,s['hangul_score']);previous=protect(current,prevscore[r['key']],pp['threshold']);new=protect(current,newscore[r['key']],np_['threshold']);experts=dict(current=current,previous=previous,new=new);h=r['crop_sha256']
            texts=dict(parent=cache['parent'][h]['text'],**{m:cache[e][h]['text'] for m,e in experts.items()});assert previous==oldcases[r['key']]['experts']['new'] and texts['previous']==oldcases[r['key']]['texts']['new']
            if phase=='test' and r['scope']=='detected':
                for m in ROUTES:
                    f=fresh[m,r['key']];assert f['expert']==experts[m] and f['text']==texts[m],('offline/fresh route or text mismatch',m,r['key']);parity[m]+=1
                    if m!='current' and f['korean_score'] is not None:probdelta[m]=max(probdelta[m],abs(f['korean_score']-(prevscore if m=='previous' else newscore)[r['key']]))
            ss={m:score(r['reference'],t) for m,t in texts.items()};cases.append(dict(r,phase=phase,experts=experts,korean_scores=dict(previous=prevscore[r['key']],new=newscore[r['key']]),texts=texts,scores=ss,GT_stratum=None if r['reference'] is None else stratum(r['reference']),Korean_GT=None if r['reference'] is None else bool(korean_label(r['reference'])),new_worse_previous=ss['new'] is not None and ss['new']['errors']>ss['previous']['errors'],new_better_previous=ss['new'] is not None and ss['new']['errors']<ss['previous']['errors']))
        quality[phase]=summaries(cases);quality[phase]['language_all_scopes']={scope:language([r for r in cases if r['scope']==scope and r['reference'] is not None]) for scope in ['native','detected']};allcases.extend(cases)
        (ROOT/(phase+'-case-results.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
        fc=[r for r in cases if r['scope']=='native' and r['domain']=='fc_a']
        for name,pool in [('formula_or_code',[r for r in fc if re.search(r'sqrt|[/^=<>]',r['reference'])]),('i_zero',[r for r in fc if re.search(r'\bi\s*=\s*0\b',r['reference'])]),('until_in_time',[r for r in fc if 'until in time' in r['reference'].lower()])]:math[phase+'|'+name]=dict(cases=len(pool),chars=sum(r['scores']['parent']['chars'] for r in pool),ids=[r['key'] for r in pool],methods=metrics(pool),false_protection={m:sum(not korean_label(r['reference']) and r['experts']['current']=='diagram' and r['experts'][m]=='parent' for r in pool) for m in ROUTES},eligible_current_diagram=sum(not korean_label(r['reference']) and r['experts']['current']=='diagram' for r in pool))
    save('quality.json',quality);save('math.json',math)
    timings=read(ROOT/'page-runtimes.json');timing={}
    for domain in ['all','mixed','fc_a','hdbpmn']:
        data=[r for r in timings if domain=='all' or r['domain']==domain];d={}
        for mode in ROUTES:
            a=[r for r in data if r['mode']==mode];d[mode]=dict(pages=len(a),boxes=sum(r['boxes'] for r in a),seconds=sum(r['request_wall_seconds'] for r in a),median_page=float(np.median([r['request_wall_seconds'] for r in a])),p95_page=float(np.quantile([r['request_wall_seconds'] for r in a],.95)),**{k:sum(r[k] for r in a) for k in ['hash_seconds','hog_seconds','CNN_with_preprocessing_transfer_seconds','switch_seconds','generation_seconds','io_seconds','outside_restore_seconds']})
        d['new_vs_current_ratio']=d['new']['seconds']/d['current']['seconds'];d['new_vs_previous_ratio']=d['new']['seconds']/d['previous']['seconds'];timing[domain]=d
    save('timing.json',timing)
    pages={p['id']:p for p in read(REPO/'data/experiments/ocr_radu_mixed_lora_20261113_01/page-audit.json')['pages']};intervals={}
    for scope in ['native','detected']:
        for domain in ['mixed','fc_a','hdbpmn']:
            group=[r for r in allcases if r['phase']=='test' and r['scope']==scope and r['domain']==domain and r['reference'] is not None]
            if not group:continue
            for baseline in ['current','previous']:
                clusters=collections.defaultdict(lambda:np.zeros(2))
                for r in group:
                    p=pages[r['page_id']];key=p['groups'][0] if p['groups'] else r['page_id'];clusters[key]+=np.array([r['scores']['new']['errors']-r['scores'][baseline]['errors'],r['scores'][baseline]['chars']])
                a=np.array(list(clusters.values()));rng=np.random.default_rng(20261113);z=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(1);delta=z[:,0]/z[:,1];intervals[scope+'|'+domain+'|new-minus-'+baseline]=dict(groups=len(a),low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975)),replicates=5000,unit='public writer / Korean page; exploratory')
    save('bootstrap.json',intervals);save('analysis-receipt.json',dict(fresh_route_and_text_parity=dict(parity),max_CNN_probability_batch_difference=probdelta,independent_DP_scores=sum(r['reference'] is not None for r in allcases)*4,previous_policy_and_all_outputs_reproduced=True,LoRA_steps=0,GT_edits=0,seconds=time.perf_counter()-start))
    print(json.dumps(dict(test={k:v for k,v in quality['test'].items() if k.endswith('|all') or k=='language_all_scopes'},timing=timing['all'],parity=dict(parity)),ensure_ascii=False))
if __name__=='__main__':main()
