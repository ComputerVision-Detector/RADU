"""One predeclared mixed-domain continuation; frozen parent, labels and inference."""
import argparse,collections,gc,hashlib,json,math,os,pathlib,random,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU')
sys.path.insert(0,str(REPO))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
from protocol import DOMAINS,norm,qualifies
def read(p):return json.load(open(ROOT/p))
def save(n,x):
    p=ROOT/n;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def completion_losses(logits,labels):
    import torch.nn.functional as F
    target=labels[:,1:];counts=(target!=-100).sum(dim=1)
    if (counts==0).any():raise ValueError('no supervised completion')
    per=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='none').reshape_as(target)
    return per.sum(dim=1)/counts
def window_loss(per_example,weights,total_samples):
    if total_samples<len(per_example) or total_samples<=0:raise ValueError('invalid accumulation denominator')
    return (per_example*weights).sum()/total_samples
def verify_sources(hashes):
    for path,expected in hashes.items():assert sha(path)==expected,('referenced source drift',path)
def validate_training_receipt(r,expected_steps):
    if not r or r.get('optimizer_steps')!=expected_steps or not r.get('frozen_parameters_unchanged') or r.get('adapter_max_change',0)<=0 or r.get('fresh_reload_matches')!=8:
        raise ValueError('complete successful training/update/freeze/reload receipt required')
    return True
def guard():
    import shutil
    assert shutil.disk_usage(ROOT).free>=8*2**30,'disk below8GiB'
    for n,h in read('data-lock.json').items():assert sha(ROOT/n)==h,('frozen experiment drift',n)
    verify_sources({**read('preservation-lock.json'),**read('source-lock.json')})
    c=read('config.json');assert sha(pathlib.Path(c['parent'])/'adapter_model.safetensors')==c['parent_sha256'],'parent drift'
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    for line in processes.splitlines():
        if line.strip():assert str(os.getpid())==line.split(',')[0].strip() or 'gnome-remote-desktop' in line,('other GPU work',line)
    return c
def resource():
    import torch,shutil
    return dict(meminfo=[l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemTotal:','MemAvailable:'))],
        memory_PSI=pathlib.Path('/proc/pressure/memory').read_text(),disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0)
def seeded():
    import numpy as np,torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def load_adapter(c,path,trainable):
    import torch
    from peft import PeftModel
    from src.training.ocr_vl_lora import load
    torch.set_num_threads(2);t=time.perf_counter();base,proc,info=load(c);model=PeftModel.from_pretrained(base,path,is_trainable=trainable)
    if not trainable:model.eval();model.requires_grad_(False)
    return model,proc,dict(strict_load=info,seconds=time.perf_counter()-t,active_adapters=list(model.active_adapters),
         trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),torch=torch.__version__,transformers=__import__('transformers').__version__,peft=__import__('peft').__version__)
def evaluate(model,proc,rows,c,name):
    import torch
    from src.training.ocr_vl_lora import encode,generation_limit
    folder=ROOT/name;folder.mkdir(exist_ok=False);start=time.perf_counter();preds=[];failures=0;before=resource()
    model.eval();proc.tokenizer.padding_side='left'
    with (folder/'predictions.jsonl').open('x') as f:
        for i,r in enumerate(rows,1):
            seeded();t=time.perf_counter();assert sha(r['image'])==r['crop_sha256']
            try:
                batch=encode(proc,[r],c,False).to(c['device'])
                with torch.inference_mode():tokens=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
                out=tokens[0,batch['input_ids'].shape[1]:]
                text=proc.tokenizer.decode(out,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                row=dict(id=r['id'],text=text,limit=generation_limit(out,128,proc.tokenizer.eos_token_id),error=None,seconds=time.perf_counter()-t)
                del batch,tokens,out
            except Exception as e:
                row=dict(id=r['id'],text='',limit=False,error=f'{type(e).__name__}: {e}',seconds=time.perf_counter()-t);failures+=1
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();preds.append(row)
            if i%100==0 or i==len(rows):print(json.dumps(dict(stage=name,done=i,total=len(rows),failures=failures,seconds=time.perf_counter()-start)),flush=True)
            if failures>=3:raise RuntimeError('three preserved inference failures; no retries')
    m=metrics(rows,preds);save(name+'/metrics.json',m);save(name+'/runtime.json',dict(calls=len(preds),failures=failures,seconds=time.perf_counter()-start,before=before,after=resource()))
    return m,preds
def metrics(rows,preds):
    from rapidfuzz.distance import Levenshtein
    assert len(rows)==len(preds) and all(r['id']==p['id'] for r,p in zip(rows,preds))
    pairs=[]
    for r,p in zip(rows,preds):
        a,b=norm(r['text']),norm(p['text']);e=Levenshtein.distance(a,b);ops=collections.Counter(x.tag for x in Levenshtein.editops(a,b))
        pairs.append((r,p,dict(errors=e,chars=len(a),exact=a==b,no_space_errors=Levenshtein.distance(a.replace(' ',''),b.replace(' ','')),no_space_chars=len(a.replace(' ','')),S=ops['replace'],D=ops['delete'],I=ops['insert'])))
    def summary(items):
        den=sum(x[2]['chars'] for x in items);err=sum(x[2]['errors'] for x in items)
        k=[x for x in items if any('\uac00'<=ch<='\ud7a3' for ch in x[0]['text']) and not any('a'<=ch.lower()<='z' for ch in x[0]['text'])]
        kd=sum(x[2]['chars'] for x in k)
        return dict(cases=len(items),pages=len({x[0]['page_id'] for x in items}),chars=den,errors=err,cer=err/den if den else None,exact=sum(x[2]['exact'] for x in items),
            no_space_errors=sum(x[2]['no_space_errors'] for x in items),no_space_chars=sum(x[2]['no_space_chars'] for x in items),
            S=sum(x[2]['S'] for x in items),D=sum(x[2]['D'] for x in items),I=sum(x[2]['I'] for x in items),failures=sum(bool(x[1]['error']) for x in items),limits=sum(bool(x[1]['limit']) for x in items),
            korean_cases=len(k),korean_chars=kd,korean_cer=sum(x[2]['errors'] for x in k)/kd if kd else None)
    result={}
    for d in DOMAINS:
        group=[x for x in pairs if x[0]['domain']==d]
        result[d]={name:summary(rs) for name,rs in [('all',group),('clean',[x for x in group if x[0]['scope_clean']]),('risk',[x for x in group if not x[0]['scope_clean']])]}
    return result
def primary(m):
    out={}
    for d in DOMAINS:
        out[d]=dict(m[d]['all' if d=='mixed' else 'clean']);out[d]['full_cer']=m[d]['all']['cer']
        out[d]['failures']=m[d]['all']['failures'];out[d]['limits']=m[d]['all']['limits']
    return out
def probe_rows(rows):
    return [r for d,n in [('mixed',4),('fc_a',2),('hdbpmn',2)] for r in [x for x in rows if x['domain']==d][:n]]
def baseline():
    c=guard();seeded();model,proc,load=load_adapter(c,c['parent'],False);save('baseline-load.json',load)
    rows=read('validation-rows.json');m,p=evaluate(model,proc,rows,c,'parent-validation');_,repeat=evaluate(model,proc,probe_rows(rows),c,'parent-repeat')
    lookup={r['id']:r['text'] for r in p};assert all(lookup[r['id']]==r['text'] for r in repeat),'baseline not repeatable'
    previous=json.load(open(REPO/'data/experiments/ocr_model_only_20261112/parent-validation/predictions.json'))['predictions']
    match=all(lookup[r['page_id']+'|'+r['region_id']]==r['text'] for r in previous)
    save('baseline-reproduction.json',dict(old_mixed_validation_predictions=len(previous),all_match=match,sentinels=len(repeat),all_sentinels_match=True))
    assert match,'previous fixed singleton baseline changed; stop before training'
    save('parent.json',dict(name='parent',checkpoint=c['parent'],adapter_sha256=c['parent_sha256'],metrics=m,primary=primary(m)))
def train(smoke=False):
    import torch
    from src.training.ocr_vl_lora import encode
    from src.training.ocr_clean_vision import frozen_digest
    c=guard();seeded();settings=c['train'];name='smoke' if smoke else 'mixed-training';out=ROOT/name;out.mkdir(exist_ok=False)
    training=read('train-rows.json');validation=read('validation-rows.json')
    if smoke:training=probe_rows(training);validation=probe_rows(validation)
    else:assert (ROOT/'parent.json').exists() and (ROOT/'smoke/verification.json').exists()
    model,proc,load=load_adapter(c,c['parent'],True);params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert params and all('.language_model.' in n and '.lora_' in n for n in params)
    initial={n:p.detach().clone() for n,p in params.items()};frozen_before=frozen_digest(model)
    opt=torch.optim.AdamW(list(params.values()),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    effective=settings['batch_size']*settings['accumulation'];epochs=1 if smoke else settings['epochs'];steps_per_epoch=math.ceil(len(training)/effective);total_steps=steps_per_epoch*epochs;step=0
    save(name+'/start-receipt.json',dict(settings=settings,load=load,training_rows=len(training),validation_rows=len(validation),optimizer_steps_planned=total_steps,
        trainable_parameters=sum(p.numel() for p in params.values()),trainable_names=list(params),frozen_before=frozen_before,data_lock_sha256=sha(ROOT/'data-lock.json'),before=resource()))
    if smoke:evaluate(model,proc,validation,c,name+'/before')
    history=[];exposures=collections.Counter();started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();proc.tokenizer.padding_side='right';order=list(range(len(training)));random.Random(42+epoch).shuffle(order);losses=[];t0=time.perf_counter()
        for start in range(0,len(order),effective):
            indices=order[start:start+effective];opt.zero_grad()
            for off in range(0,len(indices),settings['batch_size']):
                batchrows=[training[k] for k in indices[off:off+settings['batch_size']]]
                for r in batchrows:assert sha(r['image'])==r['crop_sha256'];exposures[r['domain']]+=1
                b=encode(proc,batchrows,c,True).to(c['device']);labels=b.pop('labels');output=model(**b,use_cache=False)
                per=completion_losses(output.logits,labels);w=torch.tensor([settings['domain_weights'][r['domain']] for r in batchrows],device=per.device)
                loss=window_loss(per,w,len(indices));assert torch.isfinite(loss),'nonfinite loss';loss.backward();losses.append(float(loss.detach()))
                del output,b,labels,per,w,loss
            step+=1;warmup=settings['warmup_steps'];factor=min(1.,step/warmup) if step<=warmup else .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
            for pg in opt.param_groups:pg['lr']=settings['learning_rate']*factor
            grad=torch.nn.utils.clip_grad_norm_(list(params.values()),settings['clip']);assert torch.isfinite(grad),'nonfinite gradient';opt.step()
            if step%50==0 or step==1 or start+effective>=len(order):
                print(json.dumps(dict(stage=name,epoch=epoch,step=step,total_steps=total_steps,loss=losses[-1],lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-started,resource=resource())),flush=True)
        checkpoint=out/f'epoch-{epoch}-adapter';model.save_pretrained(checkpoint)
        torch.save(dict(optimizer=opt.state_dict(),step=step,epoch=epoch,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),out/f'epoch-{epoch}-optimizer.pt')
        elapsed=time.perf_counter()-t0;m,p=evaluate(model,proc,validation,c,name+f'/epoch-{epoch}-validation')
        rec=dict(name=f'epoch-{epoch}',checkpoint=str(checkpoint),adapter_sha256=sha(checkpoint/'adapter_model.safetensors'),metrics=m,primary=primary(m),epoch=epoch,step=step,training_seconds=elapsed,
                 weighted_loss_summary=sum(losses)/steps_per_epoch,exposures_cumulative=dict(exposures))
        save(name+f'/epoch-{epoch}-result.json',rec);history.append(rec)
    delta=max(float((p-initial[n]).detach().abs().max()) for n,p in params.items());frozen_after=frozen_digest(model)
    assert delta>0 and frozen_before==frozen_after,'weight update/freeze verification failed'
    expected={r['id']:r['text'] for r in p};selectedpath=out/f'epoch-{epochs}-adapter'
    del model,opt,params,initial;gc.collect();torch.cuda.empty_cache();model,proc,fresh=load_adapter(c,str(selectedpath),False)
    _,pred=evaluate(model,proc,probe_rows(validation),c,name+'/fresh-reload');assert all(expected[r['id']]==r['text'] for r in pred),'fresh reload differs'
    save(name+'/verification.json',dict(optimizer_steps=step,training_input_forwards=sum(exposures.values()),exposures=dict(exposures),adapter_max_change=delta,frozen_parameters_unchanged=True,
          frozen_digest=frozen_after,fresh_reload_matches=len(pred),fresh_load=fresh,after=resource(),seconds=time.perf_counter()-started,smoke=smoke))
    save(name+'/history.json',history)
def select():
    guard();validate_training_receipt(read('mixed-training/verification.json'),2*math.ceil(len(read('train-rows.json'))/8))
    parent=read('parent.json');candidates=[read(f'mixed-training/epoch-{e}-result.json') for e in [1,2]]
    for r in candidates:assert sha(pathlib.Path(r['checkpoint'])/'adapter_model.safetensors')==r['adapter_sha256']
    eligible=[r for r in candidates if qualifies(parent['primary'],r['primary'])]
    chosen=min(eligible,key=lambda r:sum(r['primary'][d]['cer'] for d in DOMAINS)/3) if eligible else parent
    save('selection.json',dict(chosen=chosen,parent=parent,candidates=[dict(r,eligible=qualifies(parent['primary'],r['primary'])) for r in candidates],test_used=False,policy=read('data-lock.json')['PLAN.md'],parent_preserved=True))
    save('selection-lock.json',{n:sha(ROOT/n) for n in ['selection.json','data-lock.json','mixed-training/epoch-1-result.json','mixed-training/epoch-2-result.json','mixed-training/verification.json','mixed-training/history.json','train_job.py']})
    print(json.dumps(dict(chosen=chosen['name'],candidate_eligible=[r['name'] for r in eligible],validation_primary={r['name']:{d:r['primary'][d]['cer'] for d in DOMAINS} for r in [parent]+candidates})),flush=True)
def final():
    import torch
    c=guard()
    validate_training_receipt(read('mixed-training/verification.json'),2*math.ceil(len(read('train-rows.json'))/8))
    for n,h in read('selection-lock.json').items():assert sha(ROOT/n)==h
    chosen=read('selection.json')['chosen']
    if chosen['name']=='parent':save('final-not-run.json',dict(reason='no trained checkpoint passed validation guard; preserve parent and do not rerun its test',selected_parent=c['parent']));return
    assert sha(pathlib.Path(chosen['checkpoint'])/'adapter_model.safetensors')==chosen['adapter_sha256']
    save('test-binding.json',dict(selected=chosen['checkpoint'],selected_sha256=chosen['adapter_sha256'],test_rows_sha256=sha(ROOT/'test-rows.json'),selection_lock_sha256=sha(ROOT/'selection-lock.json'),selection_from_validation_only=True))
    model,proc,_=load_adapter(c,chosen['checkpoint'],False);_,probe=evaluate(model,proc,probe_rows(read('validation-rows.json')),c,'selected-reload')
    expected={p['id']:p['text'] for p in [json.loads(l) for l in open(ROOT/f'mixed-training/{chosen["name"]}-validation/predictions.jsonl')]};assert all(expected[r['id']]==r['text'] for r in probe)
    del model;gc.collect();torch.cuda.empty_cache();rows=read('test-rows.json')
    model,proc,_=load_adapter(c,c['parent'],False);pm,_=evaluate(model,proc,rows,c,'test-parent');del model;gc.collect();torch.cuda.empty_cache()
    model,proc,_=load_adapter(c,chosen['checkpoint'],False);cm,_=evaluate(model,proc,rows,c,'test-chosen')
    save('test-comparison.json',dict(parent=pm,chosen=cm,chosen_name=chosen['name'],scope='reused exploratory native-GT test; no detector/crop/order changes or test-based selection'))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['baseline','smoke','train','select','final']);s=a.parse_args().stage
    if s=='baseline':baseline()
    elif s in ['smoke','train']:train(s=='smoke')
    elif s=='select':select()
    else:final()
