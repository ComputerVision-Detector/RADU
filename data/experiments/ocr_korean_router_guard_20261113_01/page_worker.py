"""Versioned classifier candidate with the existing RADU bbox output contract."""
import argparse,json,pathlib,sys
from common import ROOT,REPO,read,sha
from worker import load,run_page
sys.path.insert(0,str(REPO))
def main():
    a=argparse.ArgumentParser();a.add_argument('image',type=pathlib.Path);a.add_argument('detections',type=pathlib.Path);a.add_argument('output',type=pathlib.Path);a.add_argument('--diagnostic',action='store_true');p=a.parse_args()
    if p.output.exists():raise FileExistsError('preserve previous output')
    try:
        from src.cv.ocr_dual_route_worker import merge_outputs
        d=read(p.detections)
        if sha(p.image)!=d['image_sha256']:raise ValueError('detection and recognition image mismatch')
        jobs=[dict(id=r['region_id'],image=r['image'],crop_sha256=r['crop_sha256']) for r in d['regions']]
        m,engine,ko,loading=load();policy=read(ROOT/('diagnostic-policy.json' if p.diagnostic else 'guard-policy.json'))
        pred,timing=run_page(m,engine,ko,jobs,'guard',policy);out,limits,counts=merge_outputs(d['regions'],pred)
        result=dict(lines=out,metadata=dict(model='PaddleOCR-VL-1.6 fixed LoRAs + Korean CNN guard',device='cuda:0',recognizer_called=True,generation_limit_regions=limits,
            route_counts=counts,guard_policy=policy,adoption_qualified=read(ROOT/'guard-policy.json')['enabled'],diagnostic=p.diagnostic,
            recognizer_seconds=timing['seconds']+loading['ocr']['seconds']+loading['classifier_load_seconds'],load=loading,routing_runtime=timing,
            classifier_weights_sha256=sha(ROOT/'guard.safetensors'),LoRA_optimizer_steps=0,text_task='plain-text OCR; not LaTeX structure validation'));code=0
    except Exception as e:result=dict(error=f'{type(e).__name__}: {e}');code=1
    p.output.write_text(json.dumps(result,ensure_ascii=False));return code
if __name__=='__main__':raise SystemExit(main())
