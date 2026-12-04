"""Run each GPU stage in a fresh sequential process and retain all logs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from src.training.finetune_vlm import DEFAULT,ROOT,save,sha


def main():
    stages=[('paddle_smoke',['smoke','--model','paddle']),('qwen_smoke',['smoke','--model','qwen']),
        ('paddle_train',['train','--model','paddle']),('qwen_train',['train','--model','qwen']),
        ('paddle_base_test',['evaluate','--model','paddle']),('paddle_tuned_test',['evaluate','--model','paddle','--tuned']),
        ('qwen_base_test',['evaluate','--model','qwen']),('qwen_tuned_test',['evaluate','--model','qwen','--tuned'])]
    logs=DEFAULT/'logs';logs.mkdir(parents=True,exist_ok=True)
    status={'source_sha256':sha(Path(__file__).with_name('finetune_vlm.py')),'stages':[]}
    for name,args in stages:
        print(f'START {name}',flush=True);start=time.perf_counter()
        env=dict(os.environ,PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false')
        with (logs/f'{name}.log').open('a') as log:
            process=subprocess.run([sys.executable,'-m','src.training.finetune_vlm',*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record={'name':name,'returncode':process.returncode,'seconds':time.perf_counter()-start}
        status['stages'].append(record);save(DEFAULT/'pipeline_status.json',status)
        print(json.dumps(record),flush=True)
        if process.returncode:raise SystemExit(f'{name} failed; see {logs/name}.log')
    status['complete']=True;save(DEFAULT/'pipeline_status.json',status)


if __name__=='__main__':main()
