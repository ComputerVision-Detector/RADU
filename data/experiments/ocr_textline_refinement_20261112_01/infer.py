"""Fixed LoRA eval-only singleton inference; the job files carry no reference text."""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
sys.path.insert(0,str(REPO))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main(phase):
    if (ROOT/(phase+'.predictions.jsonl')).exists():raise FileExistsError('No retries/overwrites')
    if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('Disk below 8GiB; no other files deleted')
    resources=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    assert all('gnome-remote-desktop' in line for line in resources.splitlines() if line.strip()),resources
    if phase=='test':
        assert (ROOT/'validation-decision.json').exists(),'Freeze validation decision before test'
        lock=json.loads((ROOT/'test-lock.json').read_text())
        for name,expected in lock.items():assert sha(ROOT/name)==expected,('Test protocol changed',name)
    from src.cv.ocr_lora import fixed_binding
    binding=fixed_binding()
    config=dict(binding['inference'],model=str(REPO/binding['model']),dataset=str(ROOT),device='cuda:0')
    jobs=[json.loads(x) for x in (ROOT/(phase+'-model-inputs.jsonl')).read_text().splitlines()]
    assert all(set(j)=={'job_id','image','crop_sha256','phase'} for j in jobs)
    if phase=='validation':sentinels=json.loads((ROOT/'sentinels.json').read_text())
    else:sentinels=[]
    print(json.dumps({'phase':phase,'jobs':len(jobs),'sentinels':len(sentinels),'GPU_before':resources}),flush=True)
    import numpy as np
    import torch
    from peft import PeftModel
    from src.training.ocr_vl_lora import load,encode,generation_limit
    torch.set_num_threads(2)
    started=time.perf_counter();base,processor,loading=load(config)
    model=PeftModel.from_pretrained(base,REPO/binding['adapter'],is_trainable=False)
    model.eval();model.requires_grad_(False);processor.tokenizer.padding_side='left'
    load_seconds=time.perf_counter()-started;torch.cuda.reset_peak_memory_stats('cuda:0')
    failures=0;calls=0;compute_start=time.perf_counter()
    sentinel_results=[]
    def generate(job):
        nonlocal calls
        assert sha(job['image'])==job.get('crop_sha256',job['job_id'])
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        t=time.perf_counter();calls+=1
        batch=encode(processor,[dict(image=job['image'],text='')],config,False).to('cuda:0')
        with torch.inference_mode():
            tokens=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
        generated=tokens[:,batch['input_ids'].shape[1]:]
        text=processor.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        limit=generation_limit(generated[0],128,processor.tokenizer.eos_token_id)
        del batch,tokens,generated
        return dict(job_id=job['job_id'],text=text,hit_generation_limit=limit,seconds=time.perf_counter()-t,error=None)
    for job in sentinels:
        output=generate(job);output['expected']=job['expected'];output['case_id']=job['case_id']
        output['matches']=output['text']==job['expected'];sentinel_results.append(output)
        (ROOT/'sentinel-results.json').write_text(json.dumps(sentinel_results,ensure_ascii=False,indent=2)+'\n')
        if not output['matches']:raise RuntimeError('Cached baseline mismatch; stop without changing parameters')
    with (ROOT/(phase+'.predictions.jsonl')).open('x') as f:
        for i,job in enumerate(jobs,1):
            try:result=generate(job)
            except Exception as error:
                failures+=1;result=dict(job_id=job['job_id'],text='',error=f'{type(error).__name__}: {error}',hit_generation_limit=False,seconds=None)
            f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            if i%100==0 or i==1 or i==len(jobs):
                progress=dict(phase=phase,completed=i,total=len(jobs),actual_calls=calls,failures=failures,
                    wall_seconds=round(time.perf_counter()-compute_start,3),peak_gpu_bytes=torch.cuda.max_memory_allocated('cuda:0'))
                (ROOT/'progress.json').write_text(json.dumps(progress)+'\n');print(json.dumps(progress),flush=True)
            if failures>=3:raise RuntimeError('Three failures; preserved, no repeated retries')
    runtime=dict(phase=phase,actual_calls=calls,jobs=len(jobs),sentinel_calls=len(sentinels),failures=failures,
       load_seconds=load_seconds,inference_seconds=time.perf_counter()-compute_start,
       peak_gpu_bytes=torch.cuda.max_memory_allocated('cuda:0'),strict_loading=loading,
       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
       optimizer_steps=0,config=config,resources_before=resources,
       versions=dict(torch=torch.__version__,transformers=__import__('transformers').__version__,peft=__import__('peft').__version__))
    (ROOT/(phase+'-runtime.json')).write_text(json.dumps(runtime,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(runtime,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
