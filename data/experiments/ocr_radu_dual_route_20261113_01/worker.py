"""Frozen experts. Single-call bbox routing, original order, paired wall-clock benchmark."""
import argparse,collections,contextlib,hashlib,json,os,pathlib,random,shutil,sys,threading,time
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from PIL import Image
from router import features,probability,choose,group_plan,restore,validate_jobs,ModeStates
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU');sys.path.insert(0,str(REPO))
def read(n):return json.load(open(ROOT/n))
def lines(n):return [json.loads(l) for l in open(ROOT/n) if l.strip()]
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(n,v):
    p=ROOT/n;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def guard(test=False):
    assert shutil.disk_usage(ROOT).free>=8*2**30
    for n,h in read('exec-lock.json').items():assert sha(ROOT/n)==h,('execution code/input drift',n)
    for n,h in read('source-lock.json').items():assert sha(n)==h,('original source drift',n)
    if test:
        for n,h in read('selection-lock.json').items():assert sha(ROOT/n)==h,('selection drift',n)
    import subprocess
    state=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    assert all(str(os.getpid())==l.split(',')[0].strip() or 'gnome-remote-desktop' in l for l in state.splitlines() if l.strip()),state
def seeded():
    import torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def resource():
    import torch
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        meminfo=[l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemTotal:','MemAvailable:'))],memory_PSI=pathlib.Path('/proc/pressure/memory').read_text(),disk_free_GiB=shutil.disk_usage(ROOT).free/2**30)
class Engine:
    def __init__(self,only_parent=False):
        import torch
        from peft import PeftModel
        from src.training.ocr_vl_lora import load
        torch.set_num_threads(2);seeded();self.torch=torch;self.lock=threading.RLock();self.calls=0;self.failures=0;self.switches=0
        binding=read('binding.json');self.c=dict(binding['inference'],dataset=str(ROOT),model=binding['base_model'],device='cuda:0')
        self.classifier=read('classifier.json');t=time.perf_counter();base,self.proc,info=load(self.c)
        self.model=PeftModel.from_pretrained(base,binding['parent_adapter'],adapter_name='parent',is_trainable=False)
        if not only_parent:self.model.load_adapter(binding['selected_adapter'],adapter_name='diagram',is_trainable=False)
        self.model.eval();self.model.requires_grad_(False);self.proc.tokenizer.padding_side='left';self.active='parent';torch.cuda.synchronize()
        self.load=dict(seconds=time.perf_counter()-t,strict_load=info,adapters=['parent'] if only_parent else ['parent','diagram'],trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            torch=torch.__version__,peft=__import__('peft').__version__,transformers=__import__('transformers').__version__)
        assert self.load['trainable_parameters']==0
    def activate(self,name):
        t=time.perf_counter()
        if self.active!=name:self.model.set_adapter(name);self.active=name;self.switches+=1
        self.model.eval();self.model.requires_grad_(False);self.proc.tokenizer.padding_side='left'
        return time.perf_counter()-t
    def one(self,job,prompt='OCR:',cap=128,base_only=False):
        from src.training.ocr_vl_lora import encode,generation_limit
        self.torch.cuda.synchronize();t=time.perf_counter();seeded();c=dict(self.c,prompt=prompt)
        try:
            b=encode(self.proc,[dict(image=job['image'],text='')],c,False).to(c['device'])
            self.calls+=1
            ctx=self.model.disable_adapter() if base_only else contextlib.nullcontext()
            with ctx,self.torch.inference_mode():tokens=self.model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=cap,use_cache=True)
            generated=tokens[0,b['input_ids'].shape[1]:];text=self.proc.tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            r=dict(id=job['id'],crop_sha256=job['crop_sha256'],text=text,limit=generation_limit(generated,cap,self.proc.tokenizer.eos_token_id),tokens=len(generated),error=None)
            del b,tokens,generated
        except Exception as e:
            self.failures+=1;r=dict(id=job['id'],crop_sha256=job['crop_sha256'],text='',limit=False,error=f'{type(e).__name__}: {e}',tokens=None)
        self.model.eval();self.model.requires_grad_(False);self.torch.cuda.synchronize();r['seconds']=time.perf_counter()-t
        if r['error']:
            with (ROOT/'inference-failures.jsonl').open('a') as f:
                f.write(json.dumps(dict(r,expert=self.active),ensure_ascii=False)+'\n');f.flush()
        if self.failures>=3:raise RuntimeError('three failures; preserved; no retry')
        return r
    def run_page(self,jobs,mode,policy):
        validate_jobs(jobs)
        with self.lock:
            self.torch.cuda.synchronize();start=time.perf_counter();hash_start=start
            for j in jobs:assert sha(j['image'])==j['crop_sha256']
            hash_seconds=time.perf_counter()-hash_start;classify=time.perf_counter();scores=[];choices=[]
            for j in jobs:
                if mode=='router':
                    with Image.open(j['image']) as im:rgb=np.array(im.convert('RGB'));aspect=im.width/im.height
                    vector=features(rgb);p=probability(vector,self.classifier);hp=probability(vector,self.classifier['hangul_head']);name=choose(p,aspect,policy,hp);scores.append(p)
                else:name=mode;scores.append(None)
                choices.append(name)
            class_seconds=time.perf_counter()-classify;switch_seconds=0;indexed=[];generation=0
            for expert,indices in group_plan(choices):
                switch_seconds+=self.activate(expert)
                for i in indices:
                    r=self.one(jobs[i]);r.update(expert=expert,score=scores[i]);generation+=r['seconds'];indexed.append((i,r))
            output=restore(indexed,len(jobs));self.torch.cuda.synchronize()
            return output,dict(mode=mode,boxes=len(jobs),seconds=time.perf_counter()-start,hash_seconds=hash_seconds,classifier_seconds=class_seconds,
                switch_seconds=switch_seconds,generation_seconds=generation,diagram_choices=choices.count('diagram'),failures=sum(bool(r['error']) for r in output),limits=sum(r['limit'] for r in output))
def runtime_jobs(rows):return [dict(id=r['key'],image=r['image'],crop_sha256=r['crop_sha256']) for r in rows]
def sentinels(engine):
    jobs=lines('validation-runtime-jobs.jsonl');expected=read('validation-cache.json');native=[j for j in jobs if j['id'].startswith('native|')];selected=[]
    for domain in ['hf-','fc_a:','hdbpmn:']:
        selected += [j for j in native if domain in j['id']][:2]
    out=[]
    for name in ['parent','diagram']:
        p,_=engine.run_page(selected,name,None)
        for r in p:
            value=expected[name][r['crop_sha256']];assert r['text']==value['text'] and r['limit']==value['limit'] and not r['error'],('resident adapter cache mismatch',name,r['id'])
            out.append(dict(expert=name,id=r['id'],matches=True))
    return out
def validation():
    guard();engine=Engine();save('validation-load.json',engine.load);save('resident-sentinels.json',sentinels(engine));pred=[]
    with (ROOT/'validation-missing-predictions.jsonl').open('x') as f:
        for i,j in enumerate(lines('validation-missing-jobs.jsonl'),1):
            engine.activate(j['expert']);p=engine.one(j);p['expert']=j['expert'];f.write(json.dumps(p,ensure_ascii=False)+'\n');f.flush();pred.append(p)
            if i%100==0:print(json.dumps(dict(stage='validation missing',done=i,failures=engine.failures)),flush=True)
    score0={r['key']:r for r in read('validation-scores.json')};error=0
    for j in lines('validation-runtime-jobs.jsonl')[::100]:
        with Image.open(j['image']) as im:p=probability(features(np.array(im.convert('RGB'))),engine.classifier)
        error=max(error,abs(p-score0[j['id']]['score']))
    assert error<1e-5
    save('validation-runtime.json',dict(calls=engine.calls,missing_jobs=len(pred),sentinels=12,failures=engine.failures,feature_probability_parity=error,resource=resource(),LoRA_optimizer_steps=0))
def benchmark():
    guard(True);from src.training.ocr_clean_vision import frozen_digest
    engine=Engine();save('benchmark-load.json',engine.load);save('benchmark-sentinels.json',sentinels(engine));before=frozen_digest(engine.model)
    policy=read('policy.json');rows=read('test-detected-groups.json');scores=[];runtimes=[];started=time.perf_counter();states=ModeStates()
    with (ROOT/'test-benchmark-predictions.jsonl').open('x') as f:
        for n,g in enumerate(rows,1):
            modes=['parent','router'] if int(hashlib.sha256(g['page_id'].encode()).hexdigest()[-1],16)%2==0 else ['router','parent']
            for mode in modes:
                restore_start=time.perf_counter();states.enter(mode,engine);engine.torch.cuda.synchronize();outside_restore=time.perf_counter()-restore_start
                active_start=engine.active;request_start=time.perf_counter()
                preds,timing=engine.run_page(g['jobs'],mode,policy);write_start=time.perf_counter()
                for r in preds:r['mode']=mode;f.write(json.dumps(r,ensure_ascii=False)+'\n')
                f.flush();timing.update(io_seconds=time.perf_counter()-write_start,request_wall_seconds=time.perf_counter()-request_start,
                    outside_restore_seconds=outside_restore,logical_start=active_start,logical_end=engine.active,page_id=g['page_id'],domain=g['domain'],order=modes)
                states.leave(mode,engine);runtimes.append(timing)
            if n%10==0:print(json.dumps(dict(stage='paired test',pages=n,total=len(rows),calls=engine.calls,seconds=time.perf_counter()-started)),flush=True)
    # Counterfactual B only fills missing outputs after the route is frozen; cannot change policy.
    present=read('test-cache.json')['diagram'];have=set(present)
    for r in lines('test-benchmark-predictions.jsonl'):
        if r['expert']=='diagram':have.add(r['crop_sha256'])
    extra=[j for j in lines('test-missing-jobs.jsonl') if j['expert']=='diagram' and j['crop_sha256'] not in have]
    engine.activate('diagram')
    with (ROOT/'test-counterfactual-predictions.jsonl').open('x') as f:
        for j in extra:
            r=engine.one(j);r['expert']='diagram';f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
    after=frozen_digest(engine.model);assert before==after,'in-memory frozen experts changed'
    save('test-page-runtimes.json',runtimes)
    save('benchmark-runtime.json',dict(calls=engine.calls,sentinels=12,fresh_benchmark_inputs=2*sum(len(r['jobs']) for r in rows),counterfactual_calls=len(extra),
         failures=engine.failures,seconds=time.perf_counter()-started,expert_parameters_unchanged=True,trainable_parameters=0,LoRA_optimizer_steps=0,resource=resource(),
         measurement='independent per-mode logical adapter state; pairing-only physical restoration outside each request timer; serialization/write/flush included'))
    # Native score replay still classifies pixels afresh; no GT fields enter the runtime classifier.
    out=[]
    for j in lines('test-runtime-jobs.jsonl'):
        with Image.open(j['image']) as im:rgb=np.array(im.convert('RGB'));aspect=im.width/im.height
        vector=features(rgb);out.append(dict(key=j['id'],score=probability(vector,engine.classifier),hangul_score=probability(vector,engine.classifier['hangul_head']),aspect=aspect))
    save('test-scores.json',out)
def native():
    guard(True);engine=Engine();engine.activate('diagram');started=time.perf_counter()
    jobs=[j for j in lines('test-runtime-jobs.jsonl') if j['id'].startswith('native|')]
    with (ROOT/'test-native-predictions.jsonl').open('x') as f:
        for i,j in enumerate(jobs,1):
            r=engine.one(j);r['expert']='diagram';f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
            if i%500==0:print(json.dumps(dict(stage='test native candidate',done=i,total=len(jobs),failures=engine.failures)),flush=True)
    save('native-runtime.json',dict(calls=engine.calls,failures=engine.failures,seconds=time.perf_counter()-started,load=engine.load,resource=resource()))
def refresh():
    guard();engine=Engine();save('resident-sentinels-refresh.json',sentinels(engine));s={r['key']:r for r in read('validation-scores.json')};error=0
    for j in lines('validation-runtime-jobs.jsonl')[::100]:
        with Image.open(j['image']) as im:x=features(np.array(im.convert('RGB')))
        error=max(error,abs(probability(x,engine.classifier)-s[j['id']]['score']),abs(probability(x,engine.classifier['hangul_head'])-s[j['id']]['hangul_score']))
    assert error<1e-5
    save('validation-rebind-runtime.json',dict(calls=engine.calls,missing_predictions_reused=767,feature_probability_parity=error,failures=engine.failures,resource=resource()))
def cold(jobs_path,mode,out):
    guard(True);engine=Engine(only_parent=mode=='parent');jobs=json.load(open(jobs_path));r,t=engine.run_page(jobs,mode,read('policy.json'));save(out,dict(outputs=r,timing=t,load=engine.load,resource=resource()))
def formula():
    guard(True);engine=Engine();out=[];started=time.perf_counter()
    with (ROOT/'formula-predictions.jsonl').open('x') as f:
        for j in lines('formula-jobs.jsonl'):
            for prompt,cap in [('OCR:',128),('Formula Recognition:',512)]:
                r=engine.one(j,prompt=prompt,cap=cap,base_only=True);r.update(prompt=prompt,cap=cap);f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();out.append(r)
    save('formula-runtime.json',dict(calls=engine.calls,failures=engine.failures,seconds=time.perf_counter()-started,LoRA_active=False,LoRA_optimizer_steps=0,resource=resource(),load=engine.load))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['validation','refresh','benchmark','native','cold','formula']);a.add_argument('--jobs');a.add_argument('--mode',choices=['parent','router']);a.add_argument('--out');x=a.parse_args()
    if x.stage=='validation':validation()
    elif x.stage=='refresh':refresh()
    elif x.stage=='benchmark':benchmark()
    elif x.stage=='native':native()
    elif x.stage=='cold':cold(x.jobs,x.mode,x.out)
    else:formula()
