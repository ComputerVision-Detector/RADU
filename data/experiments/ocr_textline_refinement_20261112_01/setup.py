"""Bind old corpus/scopes and model outputs; detector/recognizer jobs have no GT."""
import hashlib,json,shutil,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
PREVIOUS=ROOT.parent/'ocr_multiline_comparison_20261112_01'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main():
    if (ROOT/'source-lock.json').exists():raise FileExistsError('Already set up')
    lock=json.loads((PREVIOUS/'source-lock.json').read_text())
    assert all(sha(p)==s for p,s in lock['sha256'].items())
    assert all(sha(REPO/p)==s for p,s in lock['application'].items())
    for f in ['cases.json','test-case-results.jsonl','validation-case-results.jsonl','baseline-cache.json',
              'validation.predictions.jsonl','test.predictions.jsonl','test-evaluation.json','validation-evaluation.json',
              'sentinels.json','infer.py','baseline-provenance-verification.json']:
        lock['sha256'][str(PREVIOUS/f)]=sha(PREVIOUS/f)
    detector=REPO/'models/detection/PP-OCRv6_medium_det'
    lock['detector_files']={str(p):sha(p) for p in detector.rglob('*') if p.is_file()}
    (ROOT/'source-lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    shutil.copyfile(PREVIOUS/'cases.json',ROOT/'corpus-source.json')
    shutil.copyfile(PREVIOUS/'sentinels.json',ROOT/'sentinels.json')
    shutil.copyfile(PREVIOUS/'infer.py',ROOT/'infer.py')
    cache=json.loads((PREVIOUS/'baseline-cache.json').read_text())
    for phase in ['validation','test']:
        for line in (PREVIOUS/(phase+'.predictions.jsonl')).read_text().splitlines():
            row=json.loads(line);key=row['job_id']
            if key in cache:assert cache[key]['text']==row['text']
            cache[key]=row
    (ROOT/'prediction-cache.json').write_text(json.dumps(cache,ensure_ascii=False)+'\n')
    # The inherited runner/evaluator also reads this filename. Raw metadata is retained.
    shutil.copyfile(ROOT/'prediction-cache.json',ROOT/'baseline-cache.json')
    corpus=json.loads((ROOT/'corpus-source.json').read_text())
    for phase in ['validation','test']:
        jobs={c['crop_sha256']:dict(job_id=c['crop_sha256'],image=c['crop_path'],crop_sha256=c['crop_sha256'],phase=phase) for c in corpus if c['phase']==phase}
        (ROOT/(phase+'-detector-inputs.jsonl')).write_text(''.join(json.dumps(j)+'\n' for j in jobs.values()))
    print('Bound corpus',len(corpus),'cached outputs',len(cache),'detector weights frozen; model calls=0')


if __name__=='__main__':main()
