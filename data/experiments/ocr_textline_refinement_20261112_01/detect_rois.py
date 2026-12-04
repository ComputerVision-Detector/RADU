"""Existing fixed PP-OCRv6 model within approved ROIs, no recognition and no labels."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from line_extract import eligible

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
sys.path.insert(0,str(REPO))
os.environ['PADDLE_PDX_CACHE_HOME']=str(ROOT/'paddlex-cache')
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'
os.environ['HF_HUB_OFFLINE']='1'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main(phase):
    target=ROOT/(phase+'-detections.jsonl')
    if target.exists():raise FileExistsError('No repeated detector runs')
    if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('Disk below guard')
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    assert all('gnome-remote-desktop' in line for line in gpu.splitlines() if line.strip()),gpu
    scales=[1,2]
    if phase=='test':
        selected=json.loads((ROOT/'validation-decision.json').read_text());scales=[selected['chosen_new']['scale']]
        for name,s in json.loads((ROOT/'selection-lock.json').read_text()).items():assert sha(ROOT/name)==s,name
    lock=json.loads((ROOT/'source-lock.json').read_text())
    assert all(sha(p)==s for p,s in lock['detector_files'].items())
    from paddlex import create_model
    from src.cv.ocr_engine import _result_payload
    started=time.perf_counter()
    model=create_model(model_name='PP-OCRv6_medium_det',model_dir=str(REPO/'models/detection/PP-OCRv6_medium_det'),device='gpu:0')
    loaded=time.perf_counter()-started
    jobs=[json.loads(x) for x in (ROOT/(phase+'-detector-inputs.jsonl')).read_text().splitlines()]
    calls=0;skips=0;failures=0;temp=ROOT/'detector-input.tmp.png'
    with target.open('x') as out:
        for i,job in enumerate(jobs,1):
            assert sha(job['image'])==job['crop_sha256']
            with Image.open(job['image']) as im:rgb=im.convert('RGB')
            is_eligible=eligible(np.array(rgb))
            for scale in scales:
                tick=time.perf_counter();result=dict(job_id=job['job_id'],scale=scale,width=rgb.width,height=rgb.height,error=None)
                if not is_eligible:
                    result.update(polygons=[],scores=[],gate_reason='small_or_vertical',seconds=0);skips+=1
                else:
                    try:
                        path=Path(job['image'])
                        if scale!=1:
                            rgb.resize((rgb.width*scale,rgb.height*scale),Image.Resampling.BICUBIC).save(temp);path=temp
                        result['detector_input_sha256']=sha(path);calls+=1
                        payload=_result_payload(list(model.predict(str(path)))[0])
                        assert 'dt_polys' in payload and 'dt_scores' in payload,list(payload)
                        polygons=payload['dt_polys'].tolist() if hasattr(payload['dt_polys'],'tolist') else payload['dt_polys']
                        scores=payload['dt_scores'].tolist() if hasattr(payload['dt_scores'],'tolist') else payload['dt_scores']
                        assert len(polygons)==len(scores)
                        result.update(polygons=[[[float(x)/scale,float(y)/scale] for x,y in poly] for poly in polygons],
                                      scores=[float(s) for s in scores],gate_reason='evaluated',seconds=time.perf_counter()-tick)
                    except Exception as error:
                        failures+=1;result.update(error=f'{type(error).__name__}: {error}',polygons=[],scores=[],seconds=time.perf_counter()-tick)
                out.write(json.dumps(result,ensure_ascii=False)+'\n');out.flush()
                if failures>=3:raise RuntimeError('Three ROI detector failures; no retries')
            if i%100==0 or i==1 or i==len(jobs):
                p=dict(phase=phase,rois_done=i,rois_total=len(jobs),actual_calls=calls,geometry_skips=skips,failures=failures,wall_seconds=round(time.perf_counter()-started,2))
                (ROOT/'detector-progress.json').write_text(json.dumps(p)+'\n');print(json.dumps(p),flush=True)
    if temp.exists():temp.unlink()
    result=dict(phase=phase,scales=scales,actual_calls=calls,geometry_skips=skips,failures=failures,
                load_seconds=loaded,wall_seconds=time.perf_counter()-started,roi_inputs=len(jobs),weights_unchanged=all(sha(p)==s for p,s in lock['detector_files'].items()))
    (ROOT/(phase+'-detector-runtime.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
