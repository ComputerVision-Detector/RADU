import hashlib,importlib.util,json,pathlib,sys,shutil,os,subprocess
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU');OLD=pathlib.Path('/home/data/ocr_radu_dual_route_20261113_01');MIX=REPO/'data/experiments/ocr_radu_mixed_lora_20261113_01'
def read(p):
    with pathlib.Path(p).open() as f:return json.load(f)
def lines(p):
    with pathlib.Path(p).open() as f:return [json.loads(s) for s in f if s.strip()]
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def module(name,path):
    sys.path.insert(0,str(OLD));sys.path.insert(0,str(REPO));s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def guard(selection=False):
    assert shutil.disk_usage(REPO).free>=8*2**30
    for n,h in read(ROOT/'source-lock.json').items():assert sha(n)==h,('original drift',n)
    for n,h in read(ROOT/('selection-lock.json' if selection else 'fit-lock.json')).items():assert sha(ROOT/n)==h,('experiment drift',n)
    p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    assert all('gnome-remote-desktop' in l or l.split(',')[0].strip()==str(os.getpid()) for l in p.splitlines() if l.strip()),p
def old_engine_module():
    m=module('frozen_ocr_engine',OLD/'worker.py');m.ROOT=ROOT;return m
def resource():
    import torch
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        meminfo=[l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable')],PSI=pathlib.Path('/proc/pressure/memory').read_text(),artifact_free_GiB=shutil.disk_usage(ROOT).free/2**30,project_free_GiB=shutil.disk_usage(REPO).free/2**30)
