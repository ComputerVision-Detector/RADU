"""Same-GT scoring, source proxy versus actual expert-choice error, validation selection."""
import argparse,collections,hashlib,json,pathlib,re,sys,itertools
import numpy as np
from rapidfuzz.distance import Levenshtein
from router import choose
ROOT=pathlib.Path(__file__).resolve().parent
def read(n):return json.load(open(ROOT/n))
def lines(n):return [json.loads(l) for l in open(ROOT/n) if l.strip()]
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def norm(x):
    import unicodedata
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()
def words(targets,text):
    text=norm(text);refs=collections.Counter(norm(w) for w in targets)
    return [sum(min(n,len(re.findall(r'(?<!\w)'+re.escape(w)+r'(?!\w)',text))) for w,n in refs.items()),sum(refs.values())]
def cache(phase):
    c=read(phase+'-cache.json')
    for n in [phase+'-missing-predictions.jsonl']+(['test-native-predictions.jsonl','test-benchmark-predictions.jsonl','test-counterfactual-predictions.jsonl'] if phase=='test' else []):
        if (ROOT/n).exists():
            for r in lines(n):
                name=r['expert'];h=r['crop_sha256']
                if h in c[name]:assert c[name][h]['text']==r['text'],(name,h,'cached text drift')
                c[name][h]=r
    return c
def score(reference,pred):
    if reference is None:return None
    a,b=norm(reference),norm(pred['text'])
    return dict(errors=Levenshtein.distance(a,b),chars=len(a),exact=a==b,no_space_errors=Levenshtein.distance(a.replace(' ',''),b.replace(' ','')))
def summarize(rows,outputs):
    result={}
    for scope in ['native','detected']:
        for d in ['mixed','fc_a','hdbpmn']:
            selected=[r for r in rows if r['scope']==scope and r['domain']==d]
            if not selected:continue
            for tier in ['all','clean','risk']:
                rs=[r for r in selected if (tier=='all' or r['scope_clean']==(tier=='clean')) and r['reference'] is not None]
                pairs=[(r,score(r['reference'],outputs[r['key']])) for r in rs];den=sum(s['chars'] for _,s in pairs);err=sum(s['errors'] for _,s in pairs)
                korean=[(r,s) for r,s in pairs if re.search('[가-힣ᄀ-ᇿㄱ-ㅣ]',r['reference']) and not re.search('[A-Za-z]',r['reference'])];kd=sum(s['chars'] for _,s in korean)
                result[scope+'|'+d+'|'+tier]=dict(cases=len(rs),chars=den,errors=err,cer=err/den if den else None,exact=sum(s['exact'] for _,s in pairs),
                    failures=sum(bool(outputs[r['key']].get('error')) for r in selected if tier=='all' or r['scope_clean']==(tier=='clean')),
                    limits=sum(bool(outputs[r['key']].get('limit')) for r in selected if tier=='all' or r['scope_clean']==(tier=='clean')),
                    korean_chars=kd,korean_errors=sum(s['errors'] for _,s in korean),korean_cer=sum(s['errors'] for _,s in korean)/kd if kd else None)
    wc=[r for r in rows if r['scope']=='detected' and r['domain']=='hdbpmn' and len(r['word_targets'])>=2]
    wp=[words(r['word_targets'],outputs[r['key']]['text']) for r in wc]
    result['word_presence']=dict(crops=len(wc),found=sum(x[0] for x in wp),denominator=sum(x[1] for x in wp))
    result['whole_inputs']=dict(cases=len(rows),CER_NA=sum(r['reference'] is None for r in rows),failures=sum(bool(outputs[r['key']].get('error')) for r in rows),limits=sum(bool(outputs[r['key']].get('limit')) for r in rows))
    return result
def qualifies(base,new):
    groups=['native|'+d+'|all' if d=='mixed' else 'native|'+d+'|clean' for d in ['mixed','fc_a','hdbpmn']]
    groups+=['detected|'+d+'|all' for d in ['fc_a','hdbpmn']]
    groups+=['native|'+d+'|all' for d in ['fc_a','hdbpmn']]
    for g in groups:
        if g not in base or base[g]['chars']==0:continue
        if new[g]['errors']>base[g]['errors']:return False
        if g.startswith('native') and new[g]['exact']<base[g]['exact']:return False
    a,b=base['native|mixed|all'],new['native|mixed|all']
    if a['korean_chars'] and b['korean_errors']>a['korean_errors']:return False
    if new['word_presence']['found']<base['word_presence']['found']:return False
    if new['whole_inputs']['failures'] or new['whole_inputs']['limits']:return False
    return any(base[g]['cer']-new[g]['cer']>=.005 for g in groups if g in base and 'mixed' not in g and base[g]['chars'])
def select():
    rows=read('validation-rows.json');scores={r['key']:r for r in read('validation-scores.json')};c=cache('validation')
    base={r['key']:c['parent'][r['crop_sha256']] for r in rows};baseline=summarize(rows,base);candidates=[]
    for threshold,aspect,max_hangul in itertools.product([.5,.75,.9,.97,.995],[12,None],[.01,.05,.2]):
        policy=dict(threshold=threshold,max_aspect=aspect,max_hangul=max_hangul);out={};routes=[]
        for r in rows:
            s=scores[r['key']];name=choose(s['score'],s['aspect'],policy,s['hangul_score']);out[r['key']]=c[name][r['crop_sha256']];routes.append(name)
        metrics=summarize(rows,out);groups=['native|mixed|all','native|fc_a|clean','native|hdbpmn|clean','detected|fc_a|all','detected|hdbpmn|all']
        rank=float(np.mean([metrics[g]['cer'] for g in groups if g in metrics and metrics[g]['cer'] is not None]))
        candidates.append(dict(policy=policy,eligible=qualifies(baseline,metrics),rank_mean=rank,diagram_choices=routes.count('diagram'),metrics=metrics))
    eligible=[r for r in candidates if r['eligible']];chosen=min(eligible or candidates,key=lambda x:(x['rank_mean'],x['diagram_choices']))
    save('validation-selection.json',dict(chosen=chosen,candidates=candidates,baseline=baseline,qualified_for_adoption=bool(eligible),test_used=False,
        note='minimum regression diagnostic policy if none passes; production unchanged'))
    save('policy.json',chosen['policy'])
    names=['PLAN.md','router.py','worker.py','fit.py','prepare.py','evaluate.py','classifier.json','fit-receipt.json','binding.json','source-lock.json','validation-rows.json','test-rows.json','validation-scores.json','validation-selection.json','validation-missing-predictions.jsonl','policy.json']
    save('selection-lock.json',{n:sha(ROOT/n) for n in names})
    print(json.dumps(dict(policy=chosen['policy'],eligible=bool(eligible),diagram_choices=chosen['diagram_choices'],primary={g:chosen['metrics'][g]['cer'] for g in chosen['metrics'] if g.endswith('|all')})))
def analyze(phase):
    rows=read(phase+'-rows.json');c=cache(phase);policy=read('policy.json');s={r['key']:r for r in read(phase+'-scores.json')};outputs={k:{} for k in ['parent','diagram','router','oracle']};cases=[]
    fresh={}
    if phase=='test':
        for r in lines('test-benchmark-predictions.jsonl'):fresh[r['mode'],r['id']]=r
    for r in rows:
        h=r['crop_sha256'];a=c['parent'][h];b=c['diagram'][h];ss=s[r['key']];expert=choose(ss['score'],ss['aspect'],policy,ss.get('hangul_score',0));chosen=a if expert=='parent' else b
        if r['scope']=='detected' and phase=='test':
            assert chosen['text']==fresh['router',r['key']]['text'] and a['text']==fresh['parent',r['key']]['text'];chosen=fresh['router',r['key']];a=fresh['parent',r['key']]
        sa,sb=score(r['reference'],a),score(r['reference'],b);oracle='parent' if sa is None or sa['errors']<=sb['errors'] else 'diagram'
        for name,p in [('parent',a),('diagram',b),('router',chosen),('oracle',a if oracle=='parent' else b)]:outputs[name][r['key']]=p
        cases.append(dict(r,probability=s[r['key']]['score'],hangul_score=ss.get('hangul_score',0),expert=expert,source_proxy_target=int(r['domain']!='mixed'),
            texts=dict(parent=a['text'],diagram=b['text'],router=chosen['text']),scores=dict(parent=sa,diagram=sb,router=score(r['reference'],chosen)),
            oracle=oracle if sa is not None else None,routing_harm=bool(sa is not None and score(r['reference'],chosen)['errors']>min(sa['errors'],sb['errors'])),
            missed_gain=bool(sa is not None and expert=='parent' and sb['errors']<sa['errors']),harmful_diagram=bool(sa is not None and expert=='diagram' and sb['errors']>sa['errors'])))
    metrics={k:summarize(rows,v) for k,v in outputs.items()};summary={}
    for scope in ['native','detected']:
        for d in ['mixed','fc_a','hdbpmn']:
            rs=[r for r in cases if r['scope']==scope and r['domain']==d]
            if not rs:continue
            unequal=[r for r in rs if r['scores']['parent'] is not None and r['scores']['parent']['errors']!=r['scores']['diagram']['errors']]
            summary[scope+'|'+d]=dict(cases=len(rs),diagram_choices=sum(r['expert']=='diagram' for r in rs),CER_NA=sum(r['reference'] is None for r in rs),
                source_proxy_correct=sum((r['expert']=='diagram')==bool(r['source_proxy_target']) for r in rs),
                expert_different_error_cases=len(unequal),routing_harm_cases=sum(r['routing_harm'] for r in unequal),missed_gain=sum(r['missed_gain'] for r in rs),harmful_diagram=sum(r['harmful_diagram'] for r in rs))
    save(phase+'-evaluation.json',dict(metrics=metrics,routing_diagnostics=summary,policy=policy,
        interpretation='proxy classification is not optimal-expert accuracy; oracle uses GT and cannot be deployed'))
    (ROOT/(phase+'-case-results.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
    print(json.dumps(dict(phase=phase,metrics={k:v for k,v in metrics['router'].items() if k.endswith('|all')},routing=summary),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','validation','test']);a=p.parse_args()
    if a.stage=='select':select()
    else:analyze(a.stage)
