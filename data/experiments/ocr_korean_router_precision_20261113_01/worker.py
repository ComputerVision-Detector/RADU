"""Fresh three-way benchmark with independent adapter state and original bbox order."""
import argparse,os,json,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from common import ROOT,read,save,lines,guard,old_engine_module,resource,sha
from guard_net import KoreanGuard,PreviousGuard
from protocol import protect
MODES=['current','previous','new']
def load():
    guard(True);m=old_engine_module();engine=m.Engine();start=time.perf_counter();previous=PreviousGuard(ROOT/'previous.safetensors');new=KoreanGuard(ROOT/'guard.safetensors');engine.torch.cuda.synchronize()
    return m,engine,dict(previous=previous,new=new),dict(ocr=engine.load,classifiers_load_seconds=time.perf_counter()-start)
def run_page(m,engine,guards,jobs,mode):
    if mode not in MODES:raise ValueError('unknown routing mode')
    m.validate_jobs(jobs)
    with engine.lock:
        engine.torch.cuda.synchronize();start=time.perf_counter();t=start
        for j in jobs:assert sha(j['image'])==j['crop_sha256']
        hashsec=time.perf_counter()-t;t=time.perf_counter();base=read(ROOT/'policy.json');choices=[]
        for j in jobs:
            with m.Image.open(j['image']) as im:rgb=m.np.array(im.convert('RGB'));aspect=im.width/im.height
            x=m.features(rgb);p=m.probability(x,engine.classifier);hp=m.probability(x,engine.classifier['hangul_head']);choices.append(m.choose(p,aspect,base,hp))
        hogsec=time.perf_counter()-t;old=choices[:];scores=[None]*len(jobs);t=time.perf_counter()
        if mode!='current':
            policy=read(ROOT/('previous-policy.json' if mode=='previous' else 'diagnostic-policy.json'));indices=[i for i,c in enumerate(choices) if c=='diagram'];values=guards[mode].score_jobs([jobs[i] for i in indices])
            for i,p in zip(indices,values):scores[i]=p;choices[i]=protect(choices[i],p,policy['threshold'])
        engine.torch.cuda.synchronize();cnnsec=time.perf_counter()-t;indexed=[];switch=0.;generation=0.
        for expert,indices in m.group_plan(choices):
            switch+=engine.activate(expert)
            for i in indices:
                r=engine.one(jobs[i]);r.update(expert=expert,old_expert=old[i],korean_score=scores[i]);indexed.append((i,r));generation+=r['seconds']
        out=m.restore(indexed,len(jobs));engine.torch.cuda.synchronize()
        return out,dict(mode=mode,boxes=len(jobs),seconds=time.perf_counter()-start,hash_seconds=hashsec,hog_seconds=hogsec,CNN_with_preprocessing_transfer_seconds=cnnsec,switch_seconds=switch,generation_seconds=generation,protected=sum(a!=b for a,b in zip(choices,old)),failures=sum(bool(p['error']) for p in out),limits=sum(p['limit'] for p in out))
def benchmark():
    m,engine,guards,loading=load();save('benchmark-load.json',loading);states={k:'parent' for k in MODES};runtimes=[];start=time.perf_counter()
    from src.training.ocr_clean_vision import frozen_digest
    before=frozen_digest(engine.model);cache=read(ROOT/'test-cache.json');groups=read(ROOT/'test-detected-groups.json')
    with (ROOT/'test-predictions.jsonl').open('x') as f:
        for index,g in enumerate(groups):
            shift=index%3;modes=MODES[shift:]+MODES[:shift]
            for mode in modes:
                t=time.perf_counter();engine.activate(states[mode]);engine.torch.cuda.synchronize();outside=time.perf_counter()-t;initial=engine.active;request=time.perf_counter();pred,rt=run_page(m,engine,guards,g['jobs'],mode);write=time.perf_counter()
                for p in pred:
                    expected=cache[p['expert']][p['crop_sha256']];assert (p['text'],p['limit'],p['error'])==(expected['text'],expected['limit'],expected['error']),('expert output drift',p['id'])
                    p['mode']=mode;f.write(json.dumps(p,ensure_ascii=False)+'\n')
                f.flush();rt.update(io_seconds=time.perf_counter()-write,request_wall_seconds=time.perf_counter()-request,outside_restore_seconds=outside,logical_start=initial,logical_end=engine.active,page_id=g['page_id'],domain=g['domain'],order=modes);runtimes.append(rt);states[mode]=engine.active
            if (index+1)%20==0:print(json.dumps(dict(pages=index+1,total=len(groups),calls=engine.calls,seconds=time.perf_counter()-start)),flush=True)
    assert before==frozen_digest(engine.model),'frozen expert mutation';save('page-runtimes.json',runtimes);save('benchmark-runtime.json',dict(calls=engine.calls,failures=engine.failures,seconds=time.perf_counter()-start,LoRA_optimizer_steps=0,resource=resource()))
def score_test():
    guard(True);import torch
    torch.set_num_threads(2);ko=KoreanGuard(ROOT/'guard.safetensors');jobs=lines(ROOT/'test-runtime-jobs.jsonl');start=time.perf_counter();p=ko.score_jobs(jobs);torch.cuda.synchronize()
    save('test-korean-scores.json',[dict(id=j['id'],score=v) for j,v in zip(jobs,p)]);save('test-scoring-runtime.json',dict(inputs=len(jobs),seconds=time.perf_counter()-start,resource=resource()))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['score','benchmark']);x=a.parse_args();score_test() if x.stage=='score' else benchmark()
