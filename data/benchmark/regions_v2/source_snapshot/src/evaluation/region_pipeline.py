"""Layout-assisted cropped Qwen transcription; machine proposals are never ground truth."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.training-deps'))
EXPERIMENT=ROOT/'data/benchmark/regions_v2'
TRAINING=ROOT/'data/training/shared146_v1'


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)


def rect(value,width,height):
    if not isinstance(value,(list,tuple)) or len(value)!=4:return None
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in value):return None
    x,y,r,b=value;x=max(0,min(width,x));r=max(0,min(width,r));y=max(0,min(height,y));b=max(0,min(height,b))
    return [round(x),round(y),round(r),round(b)] if r-x>=8 and b-y>=8 else None


def area(box):return max(0,box[2]-box[0])*max(0,box[3]-box[1])
def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def union_rect(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]


def prepare(out):
    from PIL import Image
    out=Path(out);source=read(TRAINING/'split.json')
    path=out/'protocol.json'
    protocol={'version':2,'split_sha256':sha(TRAINING/'split.json'),
      'adapter':'qwen/training/best_adapter','prepared_source_sha256':sha(__file__),
      'detector':'PP-DocLayoutV3 local Paddle static weights','detector_threshold':.35,
      'max_crops':10,'minimum_anchor_coverage':.90,'padding_fraction':.008,
      'image_budget_per_page':3*1605632,'crop_max_pixels':1605632,'crop_min_pixels':256*28*28,
      'generation_max_new_tokens':3072,'do_sample':False,
      'max_total_crop_tokens':6144,
      'modes':['semantic_regions','coverage_tiles'],
      'coverage_tiles':'Three full-width overlapping tiles, 2.5% page height overlap per edge; layout-assisted low-crossing cuts near 1/3 and 2/3 height.',
      'dedup':'Exact normalized suffix/prefix lines only, adjacent spatially overlapping crops; at least 12 nonspace characters.',
      'guard':'Full-page fallback for failed/truncated/repetitive crop output, unsafe candidate coverage, or missing candidates; preserve all raw outputs.',
      'selection':'validation only: select lowest guarded CER candidate; adopt if micro CER improves >=1pp, worsened pages <=20%, and median generation latency <=3x full-page; otherwise full-page default. Diagnose the same selected candidate on the reused test set without changing selection.',
      'evaluation':'All requested pages; available raw text scored, runtime failure empty; no oracle masking or reference-guided crop selection.',
      'annotation':'All proposals draft. Verified page labels do not imply verified region labels. Only explicit human-reviewed region labels can be exported for supervised training.',
      'limits':['The test set is the previously inspected 24-page diagnostic set, not a new external holdout.',
                'Layout model and OCR anchor coverage are predictions, not verified localization ground truth.',
                'Crop inference has a larger total image/generation budget than one whole-page call; report crop count/tokens/latency.']}
    if path.exists():
        old=read(path)
        protocol['prepared_source_sha256']=old['prepared_source_sha256']
        if old!=protocol:raise ValueError('Protocol/source changed; choose a new experiment folder')
    else:save(path,protocol)
    samples=[]
    for sample in source['samples']:
        with Image.open(ROOT/sample['image']) as im:width,height=im.size
        samples.append({**sample,'width':width,'height':height})
    if not (out/'inventory.json').exists():save(out/'inventory.json',{'split_sha256':sha(TRAINING/'split.json'),'samples':samples})
    return protocol,samples


def detect(out,ids=None):
    out=Path(out);protocol,samples=prepare(out)
    if ids:samples=[s for s in samples if s['id'] in set(ids)]
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
    os.environ.setdefault('FLAGS_allocator_strategy','naive_best_fit')
    os.environ.setdefault('PADDLE_PDX_CACHE_HOME',str(ROOT/'.cache/paddlex'))
    from paddleocr import LayoutDetection
    model=LayoutDetection(model_name='PP-DocLayoutV3',model_dir=str(ROOT/'models/detection/PP-DocLayoutV3'),device='gpu:0')
    for index,sample in enumerate(samples,1):
        path=out/'layout'/f'{sample["id"]}.json'
        if path.exists():continue
        if sha(ROOT/sample['image'])!=sample['sha256']:raise ValueError('Image changed')
        started=time.perf_counter()
        result=next(iter(model.predict(str(ROOT/sample['image']),batch_size=1,threshold=.35,layout_nms=True)))
        value=result.json;value=value() if callable(value) else value
        if isinstance(value,str):value=json.loads(value)
        data=value.get('res',value)
        regions=[]
        for order,box in enumerate(data.get('boxes',[])):
            bounds=rect(box.get('coordinate'),sample['width'],sample['height'])
            if bounds is None:continue
            regions.append({'id':f'{sample["id"]}-region-{order+1:03d}','bbox':bounds,
                'kind':box.get('label','text'),'order':order,'score':float(box.get('score',0)),
                'include':True,'text':'','status':'draft','source':'PP-DocLayoutV3 proposal'})
        record={'id':sample['id'],'image_sha256':sample['sha256'],'width':sample['width'],'height':sample['height'],
            'detector_seconds':time.perf_counter()-started,'regions':regions,'status':'draft','raw':data,'execution_source_sha256':sha(__file__)}
        save(path,record)
        print(f'layout {index}/{len(samples)} {sample["id"]}: {len(regions)} draft regions',flush=True)


def image_batch(processor,image,max_pixels):
    from src.training.finetune_vlm import PROMPTS,to_device
    messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':PROMPTS['qwen']}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    old=processor.image_processor.size
    processor.image_processor.size=type(old)(shortest_edge=256*28*28,longest_edge=max_pixels)
    try:batch=processor(text=[prompt],images=[image],return_tensors='pt',padding=False)
    finally:processor.image_processor.size=old
    return to_device(batch)


def generate(model,processor,image,max_pixels,max_tokens):
    import torch
    started=time.perf_counter();batch=None;processing=0.;record={}
    try:
        batch=image_batch(processor,image,max_pixels);processing=time.perf_counter()-started
        torch.cuda.synchronize();started=time.perf_counter()
        with torch.inference_mode():tokens=model.generate(**batch,max_new_tokens=max_tokens,do_sample=False,use_cache=True)
        torch.cuda.synchronize();generated=tokens[0,batch['input_ids'].shape[1]:]
        text=processor.tokenizer.decode(generated,skip_special_tokens=True)
        eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos or []
        record={'status':'ok' if len(generated) and int(generated[-1]) in eos else 'truncated','prediction':text,
            'generated_tokens':len(generated),'input_tokens':int(batch['input_ids'].shape[1]),
            'visual_tokens':int(batch['image_grid_thw'].prod(dim=1).sum().item()/4),
            'seconds':time.perf_counter()-started,'processing_seconds':processing}
    except Exception as exc:
        record={'status':'failed','prediction':'','error':f'{type(exc).__name__}: {exc}','seconds':time.perf_counter()-started,'processing_seconds':processing,'generated_tokens':0}
        if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    finally:
        if batch is not None:del batch
    return record


def infer(out,split,mode=None,ids=None):
    from PIL import Image,ImageOps
    from src.training.finetune_vlm import load_model
    from src.evaluation.region_geometry import crop_plan,tile_plan,stitch,repetitive
    from src.evaluation.ocr_metrics import score
    out=Path(out);protocol,samples=prepare(out)
    samples=[s for s in samples if s['split']==split and (not ids or s['id'] in ids)]
    modes=[mode] if mode else protocol['modes']
    if split=='test' and mode is None:
        modes=[read(out/'selection.json')['selected_candidate']]
    for sample in samples:
        if not (out/'layout'/f'{sample["id"]}.json').exists():raise ValueError('Run layout detection first')
    path=out/f'{split}_results.json';source=sha(__file__);geometry_source=sha(Path(__file__).with_name('region_geometry.py'))
    result=read(path) if path.exists() else {'protocol_sha256':sha(out/'protocol.json'),'execution_source_sha256':source,'geometry_source_sha256':geometry_source,'split':split,'samples':[]}
    if result['execution_source_sha256']!=source or result['geometry_source_sha256']!=geometry_source or result['protocol_sha256']!=sha(out/'protocol.json'):raise ValueError('Code/protocol changed; use another experiment folder')
    indexed={r['id']:r for r in result['samples']}
    pending=[s for s in samples if s['id'] not in indexed or any(m not in indexed[s['id']]['modes'] for m in modes)]
    if not pending:print(f'{split}: requested inference already complete',flush=True);return
    model,processor,_=load_model('qwen',adapter=TRAINING/'qwen/training/best_adapter');model.eval();model.config.use_cache=True
    legacy=read(ROOT/'data/benchmark/shared_labels_20261023/results/results.json')
    legacy={s['id']:s for s in legacy['samples']}
    test_cache=read(TRAINING/'qwen/tuned_test.json')
    test_cache={s['id']:s for s in test_cache['samples']}
    for index,sample in enumerate(pending,1):
        identity=sample['id'];print(f'{split} {index}/{len(pending)} {identity}',flush=True)
        if sha(ROOT/sample['image'])!=sample['sha256']:raise ValueError('Image changed')
        with Image.open(ROOT/sample['image']) as original:image=ImageOps.exif_transpose(original).convert('RGB')
        page=indexed.get(identity)
        if page is None:
            baseline=dict(test_cache[identity]) if split=='test' else generate(model,processor,image,1605632,3072)
            if split=='test':baseline['prediction_source']='Frozen same-adapter whole-page result from the previous experiment'
            baseline['score']=score(sample['text'],baseline.get('prediction',''))
            page={'id':identity,'image_sha256':sample['sha256'],'baseline':baseline,'modes':{}}
            result['samples'].append(page);indexed[identity]=page
        layout=read(out/'layout'/f'{identity}.json')
        ocr_path=ROOT/'data/benchmark/shared_labels_20261023/results'/identity/'ocr.json'
        ocr=read(ocr_path) if ocr_path.exists() else {}
        for candidate in modes:
            if candidate in page['modes']:continue
            plan=crop_plan(sample,layout,ocr,protocol) if candidate=='semantic_regions' else tile_plan(sample,layout,protocol)
            predictions=[];reasons=list(plan['fallback_reasons']);total_tokens=0
            if not reasons:
                for region in plan['regions']:
                    remaining=protocol['max_total_crop_tokens']-total_tokens
                    if remaining<=0:reasons.append('page_crop_token_budget_exhausted');break
                    box=region['bbox'];prediction=generate(model,processor,image.crop(box),region['max_pixels'],min(3072,remaining))
                    predictions.append({**region,**prediction});total_tokens+=prediction.get('generated_tokens',0)
                    if prediction['status']!='ok':reasons.append(f'{region["id"]}:{prediction["status"]}')
                    if repetitive(prediction.get('prediction','')):reasons.append(f'{region["id"]}:repeated_long_span')
            ordered='\n'.join(p.get('prediction','').strip() for p in sorted(predictions,key=lambda p:p['order']))
            raster='\n'.join(p.get('prediction','').strip() for p in sorted(predictions,key=lambda p:(p['bbox'][1],p['bbox'][0])))
            stitched,removed=stitch(predictions)
            if not predictions and not reasons:reasons.append('no_crop_output')
            guarded=page['baseline'].get('prediction','') if reasons else stitched
            crop_seconds=sum(p.get('seconds',0) for p in predictions)
            anchor_seconds=legacy[identity].get('ocr_metadata',{}).get('inference_seconds',0) if candidate=='semantic_regions' else 0
            # Operational stage sum: detector + optional OCR anchor audit + crops + full-page on fallback.
            guarded_seconds=layout['detector_seconds']+anchor_seconds+crop_seconds+(page['baseline'].get('seconds',0) if reasons else 0)
            page['modes'][candidate]={'plan':plan,'crops':predictions,'raster_text':raster,'ordered_text':ordered,'dedup_text':stitched,'prediction':guarded,
                'fallback_reasons':reasons,'removed_duplicates':removed,'generated_tokens':total_tokens,'input_tokens':sum(p.get('input_tokens',0) for p in predictions),
                'visual_tokens':sum(p.get('visual_tokens',0) for p in predictions),'crop_seconds':crop_seconds,'anchor_audit_seconds':anchor_seconds,
                'seconds':guarded_seconds,'score':score(sample['text'],guarded),
                'raw_score':score(sample['text'],ordered) if predictions else None,'dedup_score':score(sample['text'],stitched) if predictions else None,
                'raster_score':score(sample['text'],raster) if predictions else None}
            print(f'  {candidate}: crops={len(predictions)}, tokens={total_tokens}, fallback={bool(reasons)}',flush=True)
            save(path,result)


def select(out):
    import statistics
    from src.evaluation.ocr_metrics import aggregate
    out=Path(out);data=read(out/'validation_results.json');protocol=read(out/'protocol.json');inventory=read(out/'inventory.json')
    expected={s['id'] for s in inventory['samples'] if s['split']=='validation'}
    if {s['id'] for s in data['samples']}!=expected:raise ValueError('Complete validation set required for selection')
    baseline=aggregate([s['baseline']['score'] for s in data['samples']]);candidates={}
    for mode in protocol['modes']:
        values=[s['modes'][mode] for s in data['samples']]
        metrics=aggregate([v['score'] for v in values]);worsened=sum(v['score']['cer']>s['baseline']['score']['cer'] for s,v in zip(data['samples'],values))
        ratio=statistics.median(v['seconds'] for v in values)/statistics.median(s['baseline']['seconds'] for s in data['samples'])
        candidates[mode]={'metrics':metrics,'cer_reduction_pp':100*(baseline['cer_micro']-metrics['cer_micro']),
            'worsened_pages':worsened,'worsened_rate':worsened/len(values),'median_latency_ratio':ratio,
            'fallback_pages':sum(bool(v['fallback_reasons']) for v in values)}
    winner=min(candidates,key=lambda k:candidates[k]['metrics']['cer_micro']);record=candidates[winner]
    accepted=record['cer_reduction_pp']>=1 and record['worsened_rate']<=.20 and record['median_latency_ratio']<=3
    selection={'validation_results_sha256':sha(out/'validation_results.json'),'protocol_sha256':sha(out/'protocol.json'),
        'baseline':baseline,'candidates':candidates,'selected_candidate':winner,'adopted':accepted,
        'default_policy':winner if accepted else 'full_page','test_used_for_selection':False}
    path=out/'selection.json'
    if path.exists() and read(path)!=selection:raise ValueError('Selection is frozen; do not overwrite using changed validation results')
    save(path,selection);print(json.dumps(selection,ensure_ascii=False,indent=2),flush=True)


def export_labels(out,annotations,destination):
    from src.evaluation.region_geometry import validate_annotations
    out=Path(out);inventory=read(out/'inventory.json');document=validate_annotations(read(annotations),inventory)
    indexed={s['id']:s for s in inventory['samples']};rows=[];counts=Counter()
    for sample in document['samples']:
        if sample['status']!='verified':continue
        original=indexed[sample['id']]
        for region in sample['regions']:
            if not region['include']:continue
            counts[original['split']]+=1
            rows.append({'page_id':sample['id'],'region_id':region['id'],'image':original['image'],'image_sha256':original['sha256'],
                'bbox':region['bbox'],'kind':region['kind'],'order':region['order'],'text':region['text'],
                'split':original['split'],'reviewer':sample['reviewer'],'human_confirmed':True})
    if not rows:raise ValueError('No human-verified region labels. Draft/model suggestions cannot become training ground truth.')
    save(destination,{'version':1,'source_annotations_sha256':sha(annotations),'split_sha256':inventory['split_sha256'],
        'counts':dict(counts),'train_regions':[r for r in rows if r['split']=='train'],
        'validation_regions':[r for r in rows if r['split']=='validation'],'diagnostic_test_regions':[r for r in rows if r['split']=='test']})


def pipeline(out):
    import subprocess
    out=Path(out);logs=out/'logs';logs.mkdir(parents=True,exist_ok=True)
    stages=[('detect',['detect']),('validation',['infer','--split','validation']),('selection',['select']),('test',['infer','--split','test'])]
    for name,args in stages:
        print('START '+name,flush=True)
        with (logs/f'{name}.log').open('a') as stream:
            result= subprocess.run([sys.executable,'-m','src.evaluation.region_pipeline',*args,'--output',str(out)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{name} failed; see {logs/name}.log')
        print('DONE '+name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','detect','infer','select','export-labels','pipeline']);parser.add_argument('--output',type=Path,default=EXPERIMENT);parser.add_argument('--ids',nargs='+');parser.add_argument('--split',choices=['validation','test'],default='validation');parser.add_argument('--mode',choices=['semantic_regions','coverage_tiles']);parser.add_argument('--annotations',type=Path);parser.add_argument('--destination',type=Path);args=parser.parse_args()
    if args.command=='prepare':prepare(args.output)
    elif args.command=='detect':detect(args.output,args.ids)
    elif args.command=='infer':infer(args.output,args.split,args.mode,args.ids)
    elif args.command=='select':select(args.output)
    elif args.command=='pipeline':pipeline(args.output)
    else:export_labels(args.output,args.annotations,args.destination)


if __name__=='__main__':main()
