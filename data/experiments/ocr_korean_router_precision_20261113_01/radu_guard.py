"""Isolated three-way diagnostic callable; default remains the current router."""
import os,pathlib,subprocess,tempfile,time,sys
from common import ROOT,REPO,read
sys.path.insert(0,str(REPO))
def recognize_comparison(image,device='gpu:0',*,mode='current'):
    if mode not in ['current','previous','new']:raise ValueError('current/previous/new only')
    from src.cv.ocr_dual_route import recognize_routed
    if mode=='current':return recognize_routed(image,device)
    from src.cv.ocr_lora import gpu_device,run_stage
    from PIL import Image
    if gpu_device(device)!='cuda:0':raise ValueError('validated GPU 0 required')
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='radu-ko-precision-') as directory:
        work=pathlib.Path(directory);source=work/'input.png'
        if image.ndim==3 and image.shape[2]==3:Image.fromarray(image[:,:,::-1]).save(source)
        elif image.ndim==2:Image.fromarray(image).convert('RGB').save(source)
        else:raise ValueError('BGR or grayscale input required')
        det=work/'detections.json';run_stage('detect',source,det,'gpu:0',work);data=read(det)
        if data['regions']:
            out=work/'recognition.json';command=[str(REPO/'.cache/venvs/ocr-vl-lora/bin/python'),str(ROOT/'page_worker.py'),str(source),str(det),str(out),'--mode',mode]
            env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
            with (work/'recognition.log').open('w') as log:r=subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            if not out.exists():raise RuntimeError('guard worker failed: '+(work/'recognition.log').read_text(errors='replace')[-1400:])
            result=read(out)
            if r.returncode or result.get('error'):raise RuntimeError(result.get('error','guard worker failed'))
            output,metadata=result['lines'],result['metadata']
        else:output=[];metadata=dict(model='Korean precision guard',recognizer_called=False,route_counts=dict(parent=0,diagram=0),generation_limit_regions=[],comparison_mode=mode)
        metadata.update(width=data['width'],height=data['height'],detector='unchanged PP-OCRv6_medium_det',detector_seconds=data['seconds'],total_seconds=time.perf_counter()-started)
        return '\n'.join(r['text'] for r in output),dict(lines=output,metadata=metadata,model=metadata['model'],device='cuda:0',resource='local')
