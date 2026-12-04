"""Read-only bind of existing bbox/GT/outputs; no model calls or new crop generation."""
import collections,hashlib,json,pathlib,shutil,time
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU')
MIX=REPO/'data/experiments/ocr_radu_mixed_lora_20261113_01';GUARD=REPO/'data/experiments/ocr_layout_guard_refinement_20261113_01'
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.load(open(p))
def lines(p):return [json.loads(l) for l in open(p) if l.strip()]
def save(n,r):(ROOT/n).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
def main():
    if (ROOT/'source-lock.json').exists():raise FileExistsError('prepared already')
    t=time.perf_counter();assert shutil.disk_usage(ROOT).free>8*2**30
    previous={**read(MIX/'preservation-lock.json'),**read(MIX/'source-lock.json')}
    for p,h in previous.items():assert sha(p)==h,('preserved source drift',p)
    binding=read(MIX/'selected-model-binding.json');save('binding.json',binding)
    train=read(MIX/'train-rows.json');save('train-rows.json',train);allrows={};caches={}
    corpus=read(GUARD/'corpus-source.json')
    for phase in ['validation','test']:
        native=read(MIX/(phase+'-rows.json'));rows=[];byid={r['id']:r for r in native};cache={'parent':{},'diagram':{}}
        for r in native:
            rows.append(dict(key='native|'+r['id'],scope='native',domain=r['domain'],phase=phase,page_id=r['page_id'],region_id=r['region_id'],
                image=r['image'],crop_sha256=r['crop_sha256'],source_image=r['source_image'],source_sha256=r['source_sha256'],bbox=r['bbox'],
                reference=r['text'],scope_clean=r['scope_clean'],scope_risks=r['scope_risks'],scope_kind='native_gt',word_targets=[]))
        models={'parent':'parent-validation' if phase=='validation' else 'test-parent','diagram':'mixed-training/epoch-2-validation' if phase=='validation' else 'test-chosen'}
        for name,folder in models.items():
            path=MIX/folder/'predictions.jsonl';previous[str(path)]=sha(path)
            for p in lines(path):
                r=byid[p['id']];cache[name][r['crop_sha256']]=dict(text=p['text'],limit=p['limit'],error=p['error'],provenance=str(path))
        oldpath=GUARD/(phase+'-case-results.jsonl');previous[str(oldpath)]=sha(oldpath)
        for c in lines(oldpath):
            h=c['crop_sha256'];value=dict(text=c['texts']['A'],limit=c['limits']['A'],error='prior failure' if c['failures']['A'] else None,provenance=str(oldpath))
            if h in cache['parent']:assert cache['parent'][h]['text']==value['text']
            else:cache['parent'][h]=value
        for c in corpus:
            if c['phase']!=phase or c['scope'] not in ['det','appdet']:continue
            rows.append(dict(key='detected|'+c['id'],scope='detected',domain=c['dataset'],phase=phase,page_id=c['page_id'],region_id=c['region_id'],
                image=c['crop_path'],crop_sha256=c['crop_sha256'],source_image=c['source_image'],source_sha256=c['source_sha256'],bbox=c['bbox'],reference=c['evaluation_reference'],
                scope_clean=c['scope_clean'],scope_risks=c['scope_risks'],scope_kind=c['scope_kind'],word_targets=c['word_targets']))
        assert len({r['key'] for r in rows})==len(rows)
        for i,r in enumerate(rows):
            r['input_index']=i;assert sha(r['image'])==r['crop_sha256'];previous[r['image']]=r['crop_sha256']
        save(phase+'-rows.json',rows);save(phase+'-cache.json',cache);allrows[phase]=rows
        jobs=[]
        for name in ['parent','diagram']:
            unique={r['crop_sha256']:r for r in rows}
            for h,r in unique.items():
                if h not in cache[name]:jobs.append(dict(id=h,image=r['image'],crop_sha256=h,expert=name))
        (ROOT/(phase+'-missing-jobs.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in jobs))
        caches[phase]=dict(available={k:len(v) for k,v in cache.items()},missing=dict(collections.Counter(r['expert'] for r in jobs)))
    for p in train:
        assert sha(p['image'])==p['crop_sha256'];previous[p['image']]=p['crop_sha256']
    assert not ({r['source_sha256'] for r in train}&{r['source_sha256'] for rs in allrows.values() for r in rs})
    for p in [MIX/'train-rows.json',MIX/'data-lock.json',MIX/'selection-lock.json',MIX/'selected-model-binding.json',GUARD/'corpus-source.json']:
        previous[str(p)]=sha(p)
    save('source-lock.json',previous)
    result=dict(train=len(train),counts={p:dict(collections.Counter(r['scope']+'|'+r['domain'] for r in rs)) for p,rs in allrows.items()},cache=caches,
        GT_edits=0,LoRA_steps=0,new_crop_generation=0,seconds=time.perf_counter()-t)
    save('preparation.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
