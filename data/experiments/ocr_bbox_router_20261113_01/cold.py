"""Six preselected pages, per-request process startup through restored bbox outputs."""
import hashlib,json,pathlib,subprocess,time
ROOT=pathlib.Path(__file__).resolve().parent;PY='/home/user/Desktop/RADU/.cache/venvs/ocr-vl-lora/bin/python'
def main():
    groups=json.load(open(ROOT/'test-detected-groups.json'));selected=[]
    for d in ['mixed','fc_a','hdbpmn']:
        selected += sorted([g for g in groups if g['domain']==d],key=lambda g:hashlib.sha256(('cold-v1|'+g['page_id']).encode()).hexdigest())[:2]
    folder=ROOT/'cold';folder.mkdir(exist_ok=False);records=[]
    for i,g in enumerate(selected):
        jobs=folder/(str(i)+'-jobs.json');jobs.write_text(json.dumps(g['jobs']))
        order=['parent','router'] if i%2==0 else ['router','parent']
        for mode in order:
            out=f'cold/{i}-{mode}.json';start=time.perf_counter()
            with (folder/f'{i}-{mode}.log').open('w') as log:
                r=subprocess.run([PY,str(ROOT/'worker.py'),'cold','--jobs',str(jobs),'--mode',mode,'--out',out],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if r.returncode:raise RuntimeError(f'cold request failed: {i}/{mode}, preserved log, no retry')
            x=json.load(open(ROOT/out));records.append(dict(page_id=g['page_id'],domain=g['domain'],mode=mode,boxes=len(g['jobs']),process_wall_seconds=time.perf_counter()-start,load=x['load'],timing=x['timing'],output=out))
            print(json.dumps(records[-1]),flush=True)
    (ROOT/'cold-runtime.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
