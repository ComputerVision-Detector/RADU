"""Unchanged existing detector on the selected validation pages; no test pages."""
import json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=Path('/home/user/Desktop/RADU');sys.path.insert(0,str(REPO))
os.environ['PADDLE_PDX_CACHE_HOME']=str(ROOT/'paddlex-cache');os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'


def main():
    target=ROOT/'validation-page-detections.json'
    if target.exists():raise FileExistsError('Already run')
    from paddlex import create_model
    from src.cv.ocr_engine import _result_payload
    from src.cv.ocr_lora_worker import make_crops,sha
    started=time.perf_counter();model=create_model(model_name='PP-OCRv6_medium_det',model_dir=str(REPO/'models/detection/PP-OCRv6_medium_det'),device='gpu:0')
    pages=json.loads((ROOT/'public-validation-pages.json').read_text());out=[]
    for i,p in enumerate(pages):
        assert sha(Path(p['image']))==p['source_sha256']
        raw=_result_payload(list(model.predict(p['image']))[0]);regions=make_crops(Path(p['image']),raw['dt_polys'],ROOT/'validation-det'/f'{i:02d}')
        out.append(dict(page_id=p['id'],regions=regions));target.write_text(json.dumps(out,ensure_ascii=False)+'\n')
    (ROOT/'validation-page-runtime.json').write_text(json.dumps(dict(actual_calls=len(pages),failures=0,seconds=time.perf_counter()-started),indent=2)+'\n')
    print('Validation pages',len(out),'det crops',sum(len(p['regions']) for p in out),'seconds',time.perf_counter()-started)


if __name__=='__main__':main()
