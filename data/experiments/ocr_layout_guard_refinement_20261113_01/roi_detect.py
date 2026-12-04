"""Reuse frozen 2x ROI detections; run only missing validation inputs."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent;REPO=Path('/home/user/Desktop/RADU')
PREVIOUS=ROOT.parent/'ocr_textline_refinement_20261112_01'
sys.path.insert(0,str(REPO));sys.path.insert(0,str(PREVIOUS))
from line_extract import eligible
os.environ['PADDLE_PDX_CACHE_HOME']=str(ROOT/'paddlex-cache');os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(phase):
    target=ROOT/(phase+'-detections.jsonl')
    if target.exists():raise FileExistsError('Already prepared')
    if phase=='test':
        for name,s in json.loads((ROOT/'selection-lock.json').read_text()).items():assert sha(ROOT/name)==s,name
    jobs=[json.loads(x) for x in (ROOT/(phase+'-detector-inputs.jsonl')).read_text().splitlines()]
    cached={d['job_id']:d for d in [json.loads(x) for x in (PREVIOUS/(phase+'-detections.jsonl')).read_text().splitlines()] if d['scale']==2}
    missing=[j for j in jobs if j['job_id'] not in cached]
    model=None;calls=0;skips=0;reused=0;started=time.perf_counter();temp=ROOT/'roi.tmp.png'
    if missing:
        assert phase=='validation','No unplanned new test detector calls'
        assert shutil.disk_usage(ROOT).free>=8*2**30
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=process_name','--format=csv,noheader'],text=True)
        assert all('gnome-remote-desktop' in s for s in gpu.splitlines() if s.strip()),gpu
        from paddlex import create_model
        from src.cv.ocr_engine import _result_payload
        model=create_model(model_name='PP-OCRv6_medium_det',model_dir=str(REPO/'models/detection/PP-OCRv6_medium_det'),device='gpu:0')
    with target.open('x') as out:
        for i,j in enumerate(jobs,1):
            assert sha(j['image'])==j['crop_sha256']
            if j['job_id'] in cached:row=cached[j['job_id']];reused+=1
            else:
                with Image.open(j['image']) as im:rgb=im.convert('RGB')
                row=dict(job_id=j['job_id'],scale=2,width=rgb.width,height=rgb.height,error=None)
                if not eligible(np.array(rgb)):
                    skips+=1;row.update(polygons=[],scores=[],gate_reason='small_or_vertical',seconds=0)
                else:
                    rgb.resize((rgb.width*2,rgb.height*2),Image.Resampling.BICUBIC).save(temp)
                    tick=time.perf_counter();calls+=1;v=_result_payload(list(model.predict(str(temp)))[0])
                    polys=v['dt_polys'].tolist() if hasattr(v['dt_polys'],'tolist') else v['dt_polys']
                    scores=v['dt_scores'].tolist() if hasattr(v['dt_scores'],'tolist') else v['dt_scores']
                    row.update(polygons=[[[float(x)/2,float(y)/2] for x,y in p] for p in polys],scores=[float(x) for x in scores],gate_reason='evaluated',seconds=time.perf_counter()-tick,detector_input_sha256=sha(temp))
            out.write(json.dumps(row)+'\n');out.flush()
            if i%200==0 or i==len(jobs):print(json.dumps(dict(phase=phase,done=i,total=len(jobs),calls=calls,reused=reused,skips=skips)),flush=True)
    if temp.exists():temp.unlink()
    result=dict(phase=phase,actual_calls=calls,reused_ROIs=reused,geometry_skips=skips,failures=0,seconds=time.perf_counter()-started)
    (ROOT/(phase+'-detector-runtime.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
