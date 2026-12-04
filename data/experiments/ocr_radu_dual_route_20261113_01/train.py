"""Bounded new public-only continuation; never resumes/overwrites previous runs."""
import collections,gc,json,math,os,pathlib,random,sys,time
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
from prepare import ROOT,REPO,read,save,sha,lines
sys.path.insert(0,str(REPO))
def guard():
    import shutil,subprocess
    assert shutil.disk_usage(REPO).free>=8*2**30
    for n,h in read(ROOT/'training-lock.json').items():assert sha(ROOT/n)==h,n
    for n,h in read(ROOT/'source-lock.json').items():assert sha(n)==h,n
    jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    assert all('gnome-remote-desktop' in l or l.split(',')[0].strip()==str(os.getpid()) for l in jobs.splitlines() if l.strip()),jobs
def seeded():
    import numpy as np,torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def resource():
    import torch,shutil
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,
        project_disk_free_GiB=shutil.disk_usage(REPO).free/2**30,RAM_available=[s for s in pathlib.Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable')],PSI=pathlib.Path('/proc/pressure/memory').read_text())
def predict(model,proc,c,epoch):
    import torch
    from src.training.ocr_vl_lora import encode,generation_limit
    jobs=lines(ROOT/'validation-runtime-jobs.jsonl');model.eval();proc.tokenizer.padding_side='left';start=time.perf_counter();pred=[]
    with (ROOT/f'epoch-{epoch}-validation.jsonl').open('x') as f:
        for i,j in enumerate(jobs,1):
            assert sha(j['image'])==j['crop_sha256'];seeded();t=time.perf_counter()
            b=encode(proc,[dict(image=j['image'],text='')],c,False).to(c['device'])
            with torch.inference_mode():tokens=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
            out=tokens[0,b['input_ids'].shape[1]:];r=dict(j,text=proc.tokenizer.decode(out,skip_special_tokens=True,clean_up_tokenization_spaces=False),limit=generation_limit(out,128,proc.tokenizer.eos_token_id),error=None,expert='diagram',seconds=time.perf_counter()-t)
            f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();pred.append(r);del b,tokens,out
            if i%1000==0:print(json.dumps(dict(stage='validation',epoch=epoch,done=i,total=len(jobs),seconds=time.perf_counter()-start)),flush=True)
    save(f'epoch-{epoch}-validation-runtime.json',dict(calls=len(pred),failures=0,seconds=time.perf_counter()-start,resource=resource()))
    return pred
def main():
    guard();assert not (ROOT/'training-start.json').exists()
    import torch
    from peft import PeftModel
    from src.training.ocr_vl_lora import load,encode
    from src.training.ocr_clean_vision import frozen_digest
    torch.set_num_threads(2);seeded();c=read(ROOT/'config.json');settings=c['train'];training=read(ROOT/'train-rows.json')
    assert len(training)==9920 and all(r['domain'] in ['fc_a','hdbpmn'] for r in training)
    base,proc,info=load(c);model=PeftModel.from_pretrained(base,c['parent'],is_trainable=True)
    params={n:p for n,p in model.named_parameters() if p.requires_grad};assert params and all('.language_model.' in n and '.lora_' in n for n in params)
    initial={n:p.detach().clone() for n,p in params.items()};frozen_before=frozen_digest(model);opt=torch.optim.AdamW(params.values(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    effective=8;steps_per_epoch=math.ceil(len(training)/effective);total_steps=steps_per_epoch*2;step=0;exposures=collections.Counter();history=[];start=time.perf_counter()
    save('training-start.json',dict(rows=len(training),domain_counts=dict(collections.Counter(r['domain'] for r in training)),settings=settings,planned_steps=total_steps,
        trainable_parameters=sum(p.numel() for p in params.values()),trainable_names=list(params),frozen_before=frozen_before,base_load=info,resource=resource()))
    for epoch in [1,2]:
        model.train();proc.tokenizer.padding_side='right';order=list(range(len(training)));random.Random(42+epoch).shuffle(order);losses=[];t=time.perf_counter()
        for startindex in range(0,len(order),effective):
            window=order[startindex:startindex+effective];opt.zero_grad()
            for off in range(0,len(window),2):
                rs=[training[i] for i in window[off:off+2]]
                for r in rs:assert sha(r['image'])==r['crop_sha256'];exposures[r['domain']]+=1
                b=encode(proc,rs,c,True).to(c['device']);labels=b.pop('labels');out=model(**b,use_cache=False)
                target=labels[:,1:];count=(target!=-100).sum(1);assert (count>0).all()
                tokenloss=torch.nn.functional.cross_entropy(out.logits[:,:-1].float().reshape(-1,out.logits.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='none').reshape_as(target)
                per=tokenloss.sum(1)/count;weights=torch.tensor([settings['domain_weights'][r['domain']] for r in rs],device=per.device)
                loss=(per*weights).sum()/len(window);assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach()));del out,b,labels,target,tokenloss,per,weights,loss
            step+=1;warmup=10;factor=min(1.,step/warmup) if step<=warmup else .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
            for group in opt.param_groups:group['lr']=1e-5*factor
            grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.);assert torch.isfinite(grad);opt.step()
            if step==1 or step%100==0:print(json.dumps(dict(stage='public training',epoch=epoch,step=step,total_steps=total_steps,loss=losses[-1],seconds=time.perf_counter()-start,resource=resource())),flush=True)
        folder=ROOT/f'epoch-{epoch}-adapter';model.save_pretrained(folder)
        torch.save(dict(optimizer=opt.state_dict(),step=step,epoch=epoch,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),ROOT/f'epoch-{epoch}-optimizer.pt')
        rec=dict(epoch=epoch,step=step,checkpoint=str(folder),adapter_sha256=sha(folder/'adapter_model.safetensors'),training_seconds=time.perf_counter()-t,mean_microbatch_weighted_loss=sum(losses)/len(losses),exposures=dict(exposures))
        save(f'epoch-{epoch}-training.json',rec);history.append(rec);last=predict(model,proc,c,epoch)
    delta=max(float((p-initial[n]).detach().abs().max()) for n,p in params.items());frozen_after=frozen_digest(model);assert delta>0 and frozen_before==frozen_after
    save('training-history.json',history);expected={r['crop_sha256']:r for r in last};del model,base,opt,params,initial;gc.collect();torch.cuda.empty_cache()
    base,proc,info=load(c);fresh=PeftModel.from_pretrained(base,ROOT/'epoch-2-adapter',is_trainable=False);fresh.eval();fresh.requires_grad_(False);proc.tokenizer.padding_side='left';reloads=[]
    for j in lines(ROOT/'validation-runtime-jobs.jsonl')[::700]:
        seeded();b=encode(proc,[dict(image=j['image'],text='')],c,False).to(c['device'])
        with torch.inference_mode():tok=fresh.generate(**b,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
        text=proc.tokenizer.decode(tok[0,b['input_ids'].shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False);assert text==expected[j['crop_sha256']]['text'];reloads.append(j['id'])
    assert sha(pathlib.Path(c['parent'])/'adapter_model.safetensors')==c['parent_sha256']
    save('training-verification.json',dict(optimizer_steps=step,expected_steps=2480,training_input_forwards=sum(exposures.values()),exposures=dict(exposures),adapter_max_change=delta,
        frozen_parameters_unchanged=True,frozen_digest=frozen_after,parent_preserved=True,public_only_continuation=True,fresh_reload_matches=len(reloads),reload_cases=reloads,seconds=time.perf_counter()-start,resource=resource()))
    print(json.dumps(read(ROOT/'training-verification.json')),flush=True)
if __name__=='__main__':main()
