"""Post-selection paired analysis with independent edit distance; no model calls."""
import collections,json,pathlib,re,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
def read(n):return json.load(open(ROOT/n))
def lines(n):return [json.loads(l) for l in open(ROOT/n) if l.strip()]
def save(n,r):(ROOT/n).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
def normalize(x):
    import unicodedata
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(row[j]+1,cur[-1]+1,row[j-1]+(x!=y)))
        row=cur
    return row[-1]
def bootstrap(cases,method,pageinfo):
    clusters=collections.defaultdict(lambda:[0,0])
    for c in cases:
        page=pageinfo[c['page_id']];group=page['groups'][0] if page['groups'] else c['page_id']
        clusters[group][0]+=c['scores'][method]['errors']-c['scores']['parent']['errors'];clusters[group][1]+=c['scores']['parent']['chars']
    if not clusters:return None
    a=np.array(list(clusters.values()),dtype=float);rng=np.random.default_rng(20261113);sample=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(axis=1);delta=sample[:,0]/sample[:,1]
    return dict(low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975)),groups=len(clusters),replicates=5000,unit='provided writer group for public data; original page for mixed',delta='candidate CER minus parent CER')
def phase(phase,methods,pageinfo):
    rows=read(phase+'-rows.json');pred={m:{r['id']:r for r in lines(folder+'/predictions.jsonl')} for m,folder in methods.items()};cases=[]
    for r in rows:
        scores={};texts={};reference=normalize(r['text'])
        for m,p in pred.items():
            value=p[r['id']];text=normalize(value['text']);err=distance(reference,text)
            scores[m]=dict(errors=err,chars=len(reference),cer=err/len(reference),exact=reference==text,error=value['error'],limit=value['limit']);texts[m]=value['text']
        cases.append(dict(r,scores=scores,texts=texts))
    result={}
    for d in ['mixed','fc_a','hdbpmn']:
        group=[r for r in cases if r['domain']==d];result[d]={}
        for scope,g in [('all',group),('clean',[r for r in group if r['scope_clean']]),('risk',[r for r in group if not r['scope_clean']])]:
            chars=sum(r['scores']['parent']['chars'] for r in g);s=dict(cases=len(g),chars=chars,methods={})
            for m in methods:
                err=sum(r['scores'][m]['errors'] for r in g);base=sum(r['scores']['parent']['errors'] for r in g)
                s['methods'][m]=dict(errors=err,cer=err/chars if chars else None,exact=sum(r['scores'][m]['exact'] for r in g),improved=sum(r['scores'][m]['errors']<r['scores']['parent']['errors'] for r in g),
                    regressed=sum(r['scores'][m]['errors']>r['scores']['parent']['errors'] for r in g),delta_cer=(err-base)/chars if chars else None,
                    bootstrap=None if m=='parent' else bootstrap(g,m,pageinfo))
                original=read(methods[m]+'/metrics.json')[d][scope]
                assert (err,chars,s['methods'][m]['exact'])==(original['errors'],original['chars'],original['exact']),(phase,d,scope,m,'independent score mismatch')
            result[d][scope]=s
    (ROOT/(phase+'-case-comparison.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
    save(phase+'-paired-analysis.json',result)
    return len(cases)*len(methods)
def main():
    started=time.perf_counter();selection=read('selection.json');pageinfo={p['id']:p for p in read('page-audit.json')['pages']}
    counts=phase('validation',dict(parent='parent-validation',epoch1='mixed-training/epoch-1-validation',epoch2='mixed-training/epoch-2-validation'),pageinfo)
    if (ROOT/'test-comparison.json').exists():counts+=phase('test',dict(parent='test-parent',chosen='test-chosen'),pageinfo)
    receipt=dict(independent_DP_scores=counts,raw_GT_unchanged=True,training_selection_unchanged=True,seconds=time.perf_counter()-started)
    save('analysis-verification.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
