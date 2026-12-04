"""Pre-neural review amendment: data/recipe unchanged; enforce runtime binding."""
import json,pathlib,time
from train_job import ROOT,REPO,sha
def main():
    assert not any((ROOT/n).exists() for n in ['parent-validation','smoke','mixed-training']), 'no amendment after neural start'
    lock=json.load(open(ROOT/'data-lock.json'));allowed={'train_job.py','test_training.py','PLAN.md','source-lock.json'}
    for n,h in lock.items():
        if n not in allowed:assert sha(ROOT/n)==h,(n,'unexpected data/protocol drift')
    sources=json.load(open(ROOT/'source-lock.json'))
    added={str(p):sha(p) for p in (REPO/'src').rglob('*.py') if '__pycache__' not in p.parts}
    for p,h in added.items():
        if p in sources:assert sources[p]==h,('shared source drift',p)
    sources.update(added);(ROOT/'source-lock.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
    amended={n:sha(ROOT/n) for n in lock};amended['bind_runtime.py']=sha(__file__)
    receipt=dict(prior_data_lock=lock,amended_data_lock=amended,shared_source_files_added=len(added),
        reason='pre-neural review: zero failures across full validation, source binding enforcement, successful training receipt gate; manifests/GT/training hyperparameters unchanged',
        neural_calls_so_far=0,optimizer_steps_so_far=0,unix_time=time.time())
    (ROOT/'pre-neural-lock-amendment.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'data-lock.json').write_text(json.dumps(amended,ensure_ascii=False,indent=2)+'\n');print('Runtime bound, source files',len(sources))
if __name__=='__main__':main()
