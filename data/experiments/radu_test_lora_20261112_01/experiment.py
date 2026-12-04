"""Isolated, frozen RADU test OCR experiment; never changes production selection."""
import argparse, collections, contextlib, csv, hashlib, html, json, math, os
from pathlib import Path
import random, subprocess, sys, time, unicodedata, xml.etree.ElementTree as ET

REPO = Path('/home/user/Desktop/RADU')
sys.path.insert(0, str(REPO))
ADAPTER_SHA = 'ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5'
TEST_SHA = '749b20792823b0fa01b90789a3fa6d86f50414555e1b5df583e13d5f3baab01b'

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersect(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def assignment(gt,det):
    assigned=collections.defaultdict(list); missed=[]
    for g in gt:
        candidates=[]
        for i,d in enumerate(det):
            overlap=intersect(g['bbox'],d['bbox']);coverage=overlap/area(g['bbox'])
            if coverage>=.5:
                candidates.append((coverage,overlap/(area(g['bbox'])+area(d['bbox'])-overlap),-area(d['bbox']),-i,i))
        if candidates: assigned[max(candidates)[-1]].append(g)
        else: missed.append(g)
    return dict(assigned),missed

def normalize(x):
    import re
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()

def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def score(pairs):
    from src.evaluation.ocr_v2 import summarize
    result=summarize(pairs)
    independent=sum(distance(normalize(a),normalize(b)) for a,b in pairs)
    assert independent==result['errors'],(independent,result)
    result['independent_DP_errors']=independent
    return result

def check_lock(root):
    lock=read(root/'input-lock.json')
    for name,sha in lock['hashes'].items():
        if digest(name)!=sha: raise ValueError('Input/code/weight drift: '+name)
    return lock

def prepare(root):
    from PIL import Image
    if (root/'input-lock.json').exists(): raise FileExistsError('Already prepared')
    manifest=REPO/'data/processed/radu/test.jsonl';assert digest(manifest)==TEST_SHA
    adapter=REPO/'data/experiments/ocr_v2_vl_lora/train/best-adapter';assert digest(adapter/'adapter_model.safetensors')==ADAPTER_SHA
    config=read(REPO/'configs/ocr_v2_vl_lora.json')
    config.update(generation_batch_size=1,dataset=str(root),device='cuda:0')
    sources=rows(manifest);assert len(sources)==184 and len({r['id'] for r in sources})==184
    rawpaths={s:REPO/f'data/raw/radu/fc_a/source/{s}.json' for s in ['train','test']}
    rawsets={s:read(p) for s,p in rawpaths.items()}
    image_ids={(s,r['file_name']):r for s,raw in rawsets.items() for r in raw['images']}
    anns=collections.defaultdict(list)
    for s,raw in rawsets.items():
        for a in raw['annotations']:
            if a.get('category')=='text': anns[s,a['image_id']].append(a)
    xmls=collections.defaultdict(list)
    for p in (REPO/'data/raw/radu/hdbpmn/native/data/words').rglob('*.xml'):xmls[p.stem].append(p)
    hashes={str(manifest):digest(manifest),str(Path(__file__).resolve()):digest(__file__)}
    hashes.update({str(p):digest(p) for p in rawpaths.values()})
    for p in list(adapter.glob('*.json'))+list(adapter.glob('*.safetensors'))+list((REPO/config['model']).iterdir()):
        if p.is_file(): hashes[str(p)]=digest(p)
    for rel in ['src/training/ocr_vl_lora.py','src/evaluation/ocr_metrics.py','src/evaluation/ocr_v2.py','src/cv/ocr_engine.py']:
        p=REPO/rel;hashes[str(p)]=digest(p)
    for p in (REPO/'models/detection/PP-OCRv6_medium_det').iterdir():
        if p.is_file():hashes[str(p)]=digest(p)
    pages=[];allgt=[];exclusions=[]
    for index,s in enumerate(sources):
        image=Path(s['image']);assert digest(image)==s['image_sha256'],image
        hashes[str(image)]=s['image_sha256']
        with Image.open(image) as im:
            w,h=im.size; annotations=[];annpath=None
            if s['dataset']=='fc_a':
                native_split=image.parent.name
                ir=image_ids[native_split,image.name];assert (ir['width'],ir['height'])==(w,h)
                annpath=rawpaths[native_split]
                for a in anns[native_split,ir['id']]:
                    x,y,bw,bh=a['bbox'];annotations.append((str(a['id']),a.get('text'),[x,y,x+bw,y+bh],{'unit':'text_region'}))
            else:
                candidates=xmls[image.stem];assert len(candidates)==1,(image,candidates)
                annpath=candidates[0];xml=ET.parse(annpath).getroot()
                assert (int(xml.findtext('size/width')),int(xml.findtext('size/height')))==(w,h),image
                for j,a in enumerate(xml.findall('object')):
                    b=a.find('bndbox');box=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
                    annotations.append((str(j),a.findtext('name'),box,{'unit':'word','direction':a.findtext('direction'),'degree':a.findtext('degree')}))
            hashes[str(annpath)]=digest(annpath)
            gt=[]
            for aid,text,box,meta in annotations:
                box=[max(0,math.floor(box[0])),max(0,math.floor(box[1])),min(w,math.ceil(box[2])),min(h,math.ceil(box[3]))]
                if not isinstance(text,str) or not normalize(text) or area(box)<=0:
                    exclusions.append({'page_id':s['id'],'annotation_id':aid,'reason':'empty text or invalid clipped bbox','text':text,'bbox':box});continue
                rid=f'gt-{aid}';crop=root/'gt-crops'/f'{index:03d}-{rid}.png';crop.parent.mkdir(exist_ok=True)
                im.crop(box).save(crop)
                row=dict(page_id=s['id'],dataset=s['dataset'],region_id=rid,image=str(crop),crop_sha256=digest(crop),bbox=box,text=text,**meta)
                gt.append(row);allgt.append(row)
        pages.append(dict(id=s['id'],dataset=s['dataset'],image=str(image),source_sha256=s['image_sha256'],width=w,height=h,gt=gt,annotation_file=str(annpath)))
    overlap={}
    testhash={s['image_sha256'] for s in sources}
    for split in ['train','validation','test']:
        p=REPO/f'data/processed/ocr_v2/pilot-v2/recognition_candidates.{split}.jsonl'
        overlap[split]=len(testhash & {r['source_sha256'] for r in rows(p)})
    save(root/'config.json',config);save(root/'pages.json',pages);save(root/'gt-rows.json',allgt);save(root/'gt-exclusions.json',exclusions)
    save(root/'input-lock.json',dict(hashes=hashes,adapter=str(adapter),config=config,manifest_sha256=TEST_SHA,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source_hash_overlap_with_ocr=overlap,gt_units='fc_a native text region; hdbpmn native word',coordinates='native values floor/ceil clipped to image, direct xyxy for XML; no rotation, padding or label correction',gt_scope='publisher annotation; page coverage and transcription not independently human-verified',normalization='NFC, collapse whitespace, strip, preserve case and punctuation'))
    print(json.dumps({'pages':len(pages),'gt_regions':len(allgt),'datasets':dict(collections.Counter(r['dataset'] for r in allgt)),'exclusions':len(exclusions),'native_units':dict(collections.Counter(r['unit'] for r in allgt))}),flush=True)

def detect(root):
    from PIL import Image
    check_lock(root)
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True';os.environ['PADDLE_PDX_CACHE_HOME']=str(REPO/'.cache/paddlex')
    from paddlex import create_model
    from src.cv.ocr_engine import _result_payload
    start=time.perf_counter();model=create_model(model_name='PP-OCRv6_medium_det',model_dir=str(REPO/'models/detection/PP-OCRv6_medium_det'),device='gpu:0')
    detections=[];detrows=[]
    for index,p in enumerate(read(root/'pages.json')):
        tick=time.perf_counter();result={'id':p['id'],'dataset':p['dataset'],'regions':[]}
        try:
            raw=_result_payload(list(model.predict(p['image']))[0]);polys=raw['dt_polys'];boxes=[]
            for poly in polys:
                b=[max(0,math.floor(float(min(v[0] for v in poly)))),max(0,math.floor(float(min(v[1] for v in poly)))),min(p['width'],math.ceil(float(max(v[0] for v in poly)))),min(p['height'],math.ceil(float(max(v[1] for v in poly))))]
                if area(b)<=0:raise ValueError('Invalid detector box')
                boxes.append((b,[[float(v[0]),float(v[1])] for v in poly]))
            boxes.sort(key=lambda z:(z[0][1],z[0][0],z[0][3],z[0][2]))
            with Image.open(p['image']) as im:
                for j,(b,poly) in enumerate(boxes):
                    crop=root/'det-crops'/f'{index:03d}-det-{j:04d}.png';crop.parent.mkdir(exist_ok=True);im.crop(b).save(crop)
                    row=dict(page_id=p['id'],dataset=p['dataset'],region_id=f'det-{j:04d}',image=str(crop),crop_sha256=digest(crop),bbox=b,polygon=poly,text='')
                    result['regions'].append(row);detrows.append(row)
        except Exception as e:result['error']=f'{type(e).__name__}: {e}'
        result['seconds']=time.perf_counter()-tick;detections.append(result)
        save(root/'detections.json',detections)
        print(json.dumps({'stage':'detect','pages':index+1,'regions':len(detrows),'error':result.get('error'),'seconds':time.perf_counter()-start}),flush=True)
    save(root/'det-rows.json',detrows)
    save(root/'detect-runtime.json',{'seconds':time.perf_counter()-start,'pages':len(detections),'failures':sum('error' in p for p in detections),'regions':len(detrows),'settings':'unchanged local inference.yml defaults; no recognition filter; raw image; axis aligned original-pixel crop'})

def infer(root):
    check_lock(root)
    import torch,numpy as np
    from peft import PeftModel
    from src.training.ocr_vl_lora import load,encode,generation_limit
    config=read(root/'config.json');crops=[]
    for scope in ['gt','det']:
        crops += [dict(r,scope=scope) for r in read(root/f'{scope}-rows.json')]
    for row in crops:assert digest(row['image'])==row['crop_sha256']
    start=time.perf_counter();model,proc,loading=load(config);base_load=time.perf_counter()-start
    proc.tokenizer.padding_side='left';runtime={};torch.cuda.reset_peak_memory_stats()
    save(root/'generation-lock.json',{'config':config,'rows':len(crops),'row_hashes':{s:digest(root/f'{s}-rows.json') for s in ['gt','det']},'base_load_seconds':base_load,'loading':loading,'code_sha256':digest(__file__),'versions':{'torch':torch.__version__,'transformers':__import__('transformers').__version__,'peft':__import__('peft').__version__}})
    for arm in ['base','lora']:
        if arm=='lora':model=PeftModel.from_pretrained(model,read(root/'input-lock.json')['adapter'],is_trainable=False)
        model.eval();tick=time.perf_counter();failures=0
        path=root/f'{arm}.predictions.jsonl'
        with path.open('x') as out:
            for i,row in enumerate(crops):
                t=time.perf_counter();r={k:row[k] for k in ['page_id','dataset','region_id','scope']}
                try:
                    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
                    batch=encode(proc,[row],config,False).to(config['device'])
                    with torch.inference_mode():tokens=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
                    generated=tokens[:,batch['input_ids'].shape[1]:]
                    r.update(text=proc.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0],hit_generation_limit=generation_limit(generated[0],128,proc.tokenizer.eos_token_id))
                    del batch,tokens,generated
                except Exception as e:
                    failures+=1;r.update(text='',error=f'{type(e).__name__}: {e}')
                    if 'out of memory' in str(e).lower():torch.cuda.empty_cache()
                r['seconds']=time.perf_counter()-t;out.write(json.dumps(r,ensure_ascii=False)+'\n');out.flush()
                if (i+1)%25==0 or i==0 or i+1==len(crops):
                    progress={'stage':'infer','arm':arm,'done':i+1,'total':len(crops),'seconds':time.perf_counter()-tick,'failures':failures,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
                    save(root/'progress.json',progress);print(json.dumps(progress),flush=True)
                if failures>=5:raise RuntimeError('Five failures; preserved outputs, stop systematic failure')
        runtime[arm]={'seconds':time.perf_counter()-tick,'calls':len(crops),'failures':failures,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
        save(root/'inference-runtime.json',runtime)
    check_lock(root);save(root/'preservation.json',{'original_hashes_unchanged':True,'new_optimizer_steps':0,'total_seconds':time.perf_counter()-start})

def report(root):
    from PIL import Image,ImageDraw
    pages=read(root/'pages.json');det={p['id']:p for p in read(root/'detections.json')}
    pred={arm:{(r['scope'],r['page_id'],r['region_id']):r for r in rows(root/f'{arm}.predictions.jsonl')} for arm in ['base','lora']}
    expected=sum(len(read(root/f'{s}-rows.json')) for s in ['gt','det'])
    assert all(len(p)==expected for p in pred.values())
    groups=collections.defaultdict(list);page_records=[];cases=[]
    for p in pages:
        detections=det[p['id']]['regions'];assigned,missed=assignment(p['gt'],detections)
        pr={'id':p['id'],'dataset':p['dataset'],'gt_regions':len(p['gt']),'detections':len(detections),'covered_gt':len(p['gt'])-len(missed),'missing_gt':len(missed),'unmatched_detections':len(detections)-len(assigned),'detector_error':det[p['id']].get('error'),'metrics':{}}
        for arm in ['base','lora']:
            gt_pairs=[];det_pairs=[]
            for g in p['gt']:
                r=pred[arm]['gt',p['id'],g['region_id']];gt_pairs.append((g['text'],r['text']))
                if arm=='lora':
                    b=pred['base']['gt',p['id'],g['region_id']]
                    cases.append({'page_id':p['id'],'dataset':p['dataset'],'region_id':g['region_id'],'bbox':g['bbox'],'reference':g['text'],'base':b['text'],'lora':r['text'],'base_errors':distance(normalize(g['text']),normalize(b['text'])),'lora_errors':distance(normalize(g['text']),normalize(r['text'])),'error':r.get('error'),'direction':g.get('direction','lr')})
            for index,gs in assigned.items():
                target=' '.join(g['text'] for g in sorted(gs,key=lambda g:(g['bbox'][1],g['bbox'][0],g['region_id'])))
                r=pred[arm]['det',p['id'],detections[index]['region_id']];det_pairs.append((target,r['text']))
            for scope,pairs in [('gt',gt_pairs),('det_associated',det_pairs)]:
                groups[scope,arm,p['dataset']]+=pairs
                pr['metrics'][scope+'_'+arm]=score(pairs)
        page_records.append(pr)
    metrics={scope:{dataset:{arm:score(groups[scope,arm,dataset]) for arm in ['base','lora']} for dataset in ['fc_a','hdbpmn']} for scope in ['gt','det_associated']}
    summary={'pages':len(pages),'metrics':metrics,'coverage':{dataset:{k:sum(p[k] for p in page_records if p['dataset']==dataset) for k in ['gt_regions','detections','covered_gt','missing_gt','unmatched_detections']} for dataset in ['fc_a','hdbpmn']},'prediction_counts':{arm:{'rows':len(pred[arm]),'failures':sum('error' in r for r in pred[arm].values()),'generation_limits':sum(r.get('hit_generation_limit',False) for r in pred[arm].values())} for arm in pred},'gt_exclusions':len(read(root/'gt-exclusions.json')),'limitations':['publisher GT, not newly independently human-reviewed','native text regions vs native words: different scopes','GT-associated detector CER excludes missed GT and detections without GT; not full-page end-to-end CER','native XML bbox coordinates used directly, no orientation correction','deterministic geometric ordering is not ground-truth reading order','exact source-hash overlap audit does not establish writer or near-duplicate independence']}
    save(root/'metrics.json',summary);save(root/'page-evaluation.json',page_records);save(root/'region-evaluation.json',cases)
    for filename,data in [('regions.csv',cases),('pages.csv',[{k:v for k,v in p.items() if k!='metrics'} for p in page_records])]:
        with (root/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    reportdir=root/'report';(reportdir/'thumbs').mkdir(parents=True,exist_ok=True)
    fragments=['<!doctype html><meta charset="utf-8"><title>RADU test LoRA evaluation</title><style>body{font:15px system-ui;margin:30px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:5px;white-space:pre-wrap}img{max-width:700px}details{margin:15px 0}.bad{background:#ffe3e3}.good{background:#e0f5e0}</style><h1>RADU test: fixed base vs selected LoRA</h1><p>Green: publisher GT. Red: fixed detector. GT crop CER and GT-associated detector CER are separate. No training.</p><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>']
    for index,p in enumerate(pages):
        with Image.open(p['image']) as source:
            im=source.convert('RGB');im.thumbnail((850,850));sx=im.width/p['width'];sy=im.height/p['height'];draw=ImageDraw.Draw(im)
            for g in p['gt']:draw.rectangle([g['bbox'][0]*sx,g['bbox'][1]*sy,g['bbox'][2]*sx,g['bbox'][3]*sy],outline='#10a040',width=2)
            for d in det[p['id']]['regions']:draw.rectangle([d['bbox'][0]*sx,d['bbox'][1]*sy,d['bbox'][2]*sx,d['bbox'][3]*sy],outline='#e33c32',width=1)
            im.save(reportdir/'thumbs'/f'{index:03d}.jpg',quality=82)
        fragments.append('<details><summary>'+html.escape(p['id'])+'</summary><img loading="lazy" src="thumbs/'+f'{index:03d}.jpg'+'"><h3>GT crops</h3><table><tr><th>GT</th><th>Base</th><th>LoRA</th><th>Errors base → LoRA</th></tr>')
        for c in [c for c in cases if c['page_id']==p['id']]:
            cls='good' if c['lora_errors']<c['base_errors'] else 'bad' if c['lora_errors']>c['base_errors'] else ''
            fragments.append('<tr class="'+cls+'">'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [c['reference'],c['base'],c['lora'],str(c['base_errors'])+' → '+str(c['lora_errors'])])+'</tr>')
        fragments.append('</table><h3>Actual detected crops: base / LoRA</h3><table><tr><th>Box</th><th>Base</th><th>LoRA</th></tr>')
        for d in det[p['id']]['regions']:
            fragments.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [d['bbox'],pred['base']['det',p['id'],d['region_id']]['text'],pred['lora']['det',p['id'],d['region_id']]['text']])+'</tr>')
        fragments.append('</table></details>')
    (reportdir/'index.html').write_text('\n'.join(fragments))
    check_lock(root);save(root/'verification.json',{'all_184_pages':len(pages)==184,'expected_predictions_per_arm':expected,'prediction_counts_equal':True,'independent_DP_matches_all_errors':True,'original_hashes_unchanged':True,'optimizer_steps':0})
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def selftest():
    assert distance('abc','adc')==1
    assert distance('abc','')==3
    assert distance('','abcd')==4
    assert normalize(' e\u0301\n x ')==normalize('é x')
    g=[dict(bbox=[0,0,10,10],text='a'),dict(bbox=[20,0,30,10],text='b')]
    a,m=assignment(g,[dict(bbox=[0,0,30,10])]);assert len(a[0])==2 and not m
    a,m=assignment(g,[]);assert len(m)==2 and not a
    a,m=assignment(g,[dict(bbox=[0,0,4,10])]);assert len(m)==2
    r=score([('abc',''),('x','xx')]);assert r['reference_units']==4 and r['errors']==4
    print('SELFTEST PASS: edit distance, empty predictions, Unicode, many-to-one assignment, missing detections, threshold, denominator')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--stage',choices=['prepare','detect','infer','report','selftest'],required=True);args=parser.parse_args()
    os.chdir(REPO)
    if args.stage=='selftest':selftest()
    else:globals()[args.stage](args.root)
