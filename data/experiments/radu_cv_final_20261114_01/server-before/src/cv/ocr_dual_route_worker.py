"""One selected expert per existing bbox; preserve RADU's text/bbox contract."""
from __future__ import annotations
import argparse,hashlib,json,pathlib,sys,time

def merge_outputs(regions,predictions):
    if len(regions)!=len(predictions):raise ValueError('라우팅 OCR bbox 출력 수가 다릅니다.')
    output=[];limits=[];counts=dict(parent=0,diagram=0)
    for r,p in zip(regions,predictions):
        if r['region_id']!=p['id'] or r['crop_sha256']!=p['crop_sha256']:raise ValueError('라우팅 OCR bbox 순서 또는 crop이 다릅니다.')
        if p.get('error'):raise RuntimeError(f"bbox {p['id']}: {p['error']}")
        if p['expert'] not in counts:raise ValueError('검증하지 않은 OCR expert입니다.')
        counts[p['expert']]+=1
        if p.get('limit'):limits.append(p['id'])
        output.append(dict(id=r['region_id'],text=p['text'],bbox=r['bbox'],crop_sha256=r['crop_sha256'],confidence=None,
            ocr_route=p['expert'],route_score=p.get('score')))
    return output,limits,counts

def run(image,detections,device):
    from src.cv.ocr_lora import ROOT,gpu_device
    experiment=ROOT/'data/experiments/ocr_radu_dual_route_20261113_01';sys.path.insert(0,str(experiment))
    from worker import Engine,guard,sha,read
    deploy=json.loads((experiment/'deployment.json').read_text())
    for n,h in deploy['files'].items():
        if sha(experiment/n)!=h:raise ValueError('두 경로 OCR 배포 binding이 변경됐습니다.')
    for n,h in deploy.get('installed_files',{}).items():
        if sha(n)!=h:raise ValueError('두 경로 OCR 설치 코드가 변경됐습니다.')
    if gpu_device(device)!='cuda:0':raise ValueError('두 경로 OCR은 검증된 GPU 0을 선택해 주세요.')
    data=json.loads(detections.read_text())
    if sha(image)!=data['image_sha256']:raise ValueError('검출·인식 원본이 다릅니다.')
    jobs=[dict(id=r['region_id'],image=r['image'],crop_sha256=r['crop_sha256']) for r in data['regions']]
    guard(True);engine=Engine();pred,timing=engine.run_page(jobs,'router',read('policy.json'));output,limits,counts=merge_outputs(data['regions'],pred)
    return dict(lines=output,metadata=dict(device='cuda:0',recognizer_called=bool(jobs),generation_limit_regions=limits,route_counts=counts,
        route_policy=read('policy.json'),validation_qualified=deploy['validation_qualified'],selected_epoch=deploy['selected_epoch'],
        parent_adapter_sha256=read('binding.json')['parent_sha256'],english_adapter_sha256=read('binding.json')['selected_adapter_sha256'],
        model='PaddleOCR-VL-1.6 + bbox-routed LoRA',text_task='plain-text OCR; LaTeX structure not validated',
        recognizer_seconds=timing['seconds']+engine.load['seconds'],routing_runtime=timing,load=engine.load,
        peak_gpu_bytes=engine.torch.cuda.max_memory_allocated()))

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);p.add_argument('--detections',type=pathlib.Path,required=True);p.add_argument('--device',required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError('기존 출력은 보존합니다.')
    try:result=run(a.image,a.detections,a.device);code=0
    except Exception as e:result=dict(error=f'{type(e).__name__}: {e}');code=1
    a.output.write_text(json.dumps(result,ensure_ascii=False));return code
if __name__=='__main__':raise SystemExit(main())
