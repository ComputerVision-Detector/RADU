"""Opt-in resident bbox OCR service; no app configuration or default modifications."""
import argparse,json,pathlib,time
from worker import Engine,guard,read
from router import validate_jobs
class BboxOCR:
    def __init__(self):
        guard(True);self.engine=Engine();self.policy=read('policy.json')
    def predict(self,jobs,mode='router'):
        if mode not in ['parent','router']:raise ValueError('parent or router only; formula remains separate')
        validate_jobs(jobs)
        return self.engine.run_page(jobs,mode,self.policy)
def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--output',required=True);p.add_argument('--mode',default='router',choices=['parent','router']);a=p.parse_args()
    target=pathlib.Path(a.output)
    if target.exists():raise FileExistsError('existing output is preserved')
    with open(a.jobs) as f:jobs=json.load(f)
    validate_jobs(jobs);start=time.perf_counter();engine=BboxOCR();out,timing=engine.predict(jobs,a.mode)
    with target.open('x') as f:json.dump(dict(outputs=out,timing=timing,load=engine.engine.load,request_wall_seconds=time.perf_counter()-start),f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
