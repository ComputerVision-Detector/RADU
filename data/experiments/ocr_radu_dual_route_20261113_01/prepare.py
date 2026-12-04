"""Approve only manifest-derived native transcription; existing inputs stay in place."""
import collections,hashlib,json,pathlib,shutil,time
from protocol import public_training,domain_weights
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU')
OLD=REPO/'data/experiments/ocr_bbox_router_20261113_01';MIX=REPO/'data/experiments/ocr_radu_mixed_lora_20261113_01'
HOOKS=['src/cv/ocr_engine.py','src/web/backend/app.py','src/web/frontend/index.html','src/web/frontend/app.js']
def read(p):
    with pathlib.Path(p).open() as f:return json.load(f)
def lines(p):
    with pathlib.Path(p).open() as f:return [json.loads(s) for s in f if s.strip()]
def save(n,v):(ROOT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    assert not (ROOT/'source-lock.json').exists();assert shutil.disk_usage(REPO).free>=8*2**30
    source=read(OLD/'source-lock.json')
    for p,h in source.items():assert sha(p)==h,('previous source drift',p)
    manifests={s:lines(REPO/'data/processed/radu'/(s+'.jsonl')) for s in ['train','validation','test']}
    for s,rs in manifests.items():
        for r in rs:assert sha(r['image'])==r['image_sha256']
        source[str(REPO/'data/processed/radu'/(s+'.jsonl'))]=sha(REPO/'data/processed/radu'/(s+'.jsonl'))
    training=public_training(read(MIX/'train-rows.json'),manifests['train']);assert len(training)==9920
    trainpages={r['page_id'] for r in training};assert trainpages<={r['id'] for r in manifests['train']}
    assert not any(r['domain']=='mixed' for r in training)
    save('train-rows.json',training);counts=dict(collections.Counter(r['domain'] for r in training))
    for phase in ['validation','test']:
        rows=read(OLD/(phase+'-rows.json'));save(phase+'-rows.json',rows)
        trainhash={r['source_sha256'] for r in training};assert not trainhash&{r['source_sha256'] for r in rows}
        save(phase+'-cache.json',dict(parent=read(OLD/(phase+'-cache.json'))['parent'],diagram={}))
        shutil.copyfile(OLD/(phase+'-runtime-jobs.jsonl'),ROOT/(phase+'-runtime-jobs.jsonl'))
        if phase=='validation':shutil.copyfile(OLD/(phase+'-scores.json'),ROOT/(phase+'-scores.json'))
        for r in rows:assert sha(r['image'])==r['crop_sha256']
    for r in training:assert sha(r['image'])==r['crop_sha256']
    shutil.copyfile(OLD/'classifier.json',ROOT/'classifier.json');shutil.copyfile(OLD/'test-detected-groups.json',ROOT/'test-detected-groups.json')
    for n in ['classifier.json','validation-scores.json','test-detected-groups.json']:
        source[str(OLD/n)]=sha(OLD/n)
    groups=read(ROOT/'test-detected-groups.json');jobs={j['crop_sha256']:j for g in groups for j in g['jobs']}
    (ROOT/'test-missing-jobs.jsonl').write_text(''.join(json.dumps(dict(j,expert='diagram'))+'\n' for j in jobs.values()))
    for n in HOOKS:
        p=REPO/n;dest=ROOT/'source-before'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        source.pop(str(p),None)
    save('hook-before.json',{n:sha(REPO/n) for n in HOOKS})
    base=read(MIX/'config.json');base['dataset']=str(ROOT);base['train'].update(domain_weights=domain_weights(counts),domain_expected_mass=dict(fc_a=.5,hdbpmn=.5))
    save('config.json',base);save('binding.json',read(OLD/'binding.json'))
    save('source-lock.json',source)
    save('preparation.json',dict(approved_manifest=str(REPO/'data/processed/radu'),manifest_counts={s:len(rs) for s,rs in manifests.items()},train_crops=counts,train_pages=len(trainpages),
        training_origin='public-only continuation from previously mixed parent',structure_completion_used_as_OCR=False,LaTeX_structure_GT=False,other_raw_datasets_added=False,GT_edits=0,source_files=len(source)))
    names=['PLAN.md','protocol.py','train.py','prepare.py','router.py','worker.py','evaluate.py','choose_model.py','config.json','source-lock.json','train-rows.json','validation-rows.json','test-rows.json','classifier.json','validation-scores.json']
    save('training-lock.json',{n:sha(ROOT/n) for n in names});print(json.dumps(read(ROOT/'preparation.json')))
if __name__=='__main__':main()
