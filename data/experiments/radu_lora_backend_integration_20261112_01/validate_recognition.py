"""Replay existing mixed-language OCR test through the production recognizer.

GT crops isolate recognition. This is reused exploratory test data, not a new
independent full-page benchmark. No detector, label edit or training is used.
"""
from pathlib import Path
import collections,gc,hashlib,json,random,sys,time
sys.path.insert(0,'/home/user/Desktop/RADU')
import numpy as np
import torch
from src.cv.ocr_lora import ROOT,fixed_binding
from src.cv.ocr_lora_worker import recognize
from src.training.ocr_vl_lora import load,encode
from src.evaluation.ocr_v2 import summarize
from src.evaluation.ocr_metrics import normalize

root=Path(__file__).resolve().parent
dataset=ROOT/'data/processed/ocr_v2/pilot-v2'
rows=[json.loads(l) for l in (dataset/'recognition_candidates.test.jsonl').read_text().splitlines()]
pages={p['id']:p for p in [json.loads(l) for l in (dataset/'pages.jsonl').read_text().splitlines()]}
binding=fixed_binding()
for row in rows:
    row['image']=str(dataset/row['image'])
    assert hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()==row['crop_sha256']
assert len(rows)==235
(root/'recognition-input-lock.json').write_text(json.dumps({'rows':len(rows),'pages':len({r['page_id'] for r in rows}),'test_rows_file_sha256':hashlib.sha256((dataset/'recognition_candidates.test.jsonl').read_bytes()).hexdigest(),'scope':'existing reused exploratory OCR test, native screened text GT crops; no independent page/writer claim','protocol':binding['inference']},indent=2))
config=dict(binding['inference'],model=str(ROOT/binding['model']),dataset=str(dataset),device='cuda:0')
base,processor,_=load(config);base.eval();processor.tokenizer.padding_side='left';before=[]
for row in rows:
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    batch=encode(processor,[row],config,False).to('cuda:0')
    with torch.inference_mode():tokens=base.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True)
    before.append(processor.batch_decode(tokens[:,batch['input_ids'].shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0])
del base,processor,batch,tokens;gc.collect();torch.cuda.empty_cache()
grouped=collections.defaultdict(list)
for row in rows:grouped[row['page_id']].append(row)
after={};tick=time.perf_counter();(root/'recognition-replay').mkdir(exist_ok=True)
for index,(page_id,part) in enumerate(grouped.items()):
    image=Path(pages[page_id]['image']);assert hashlib.sha256(image.read_bytes()).hexdigest()==pages[page_id]['source_sha256']
    folder=root/'recognition-replay'/page_id;folder.mkdir(exist_ok=True)
    detection=folder/'gt-crop-input.json'
    regions=[{'region_id':r['region_id'],'image':r['image'],'bbox':r.get('crop_bbox',r['bbox']),'crop_sha256':r['crop_sha256']} for r in part]
    detection.write_text(json.dumps({'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'regions':regions,'scope':'GT crops only; detector intentionally bypassed to isolate recognition'}))
    output=recognize(image,folder/'unused-output.json','gpu:0',detection)
    (folder/'production-recognizer-output.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    for result in output['lines']:after[page_id,result['id']]=result['text']
    gc.collect();torch.cuda.empty_cache()
    print(json.dumps({'recognition_replay_pages':index+1,'total_pages':len(grouped),'crop_predictions':len(after),'seconds':time.perf_counter()-tick}),flush=True)
pairs={arm:[(r['text'],prediction) for r,prediction in zip(rows,texts)] for arm,texts in [('base',before),('lora',[after[r['page_id'],r['region_id']] for r in rows])]}
metrics={arm:summarize(values) for arm,values in pairs.items()}
cases=[{'page_id':r['page_id'],'region_id':r['region_id'],'reference':r['text'],'base':b,'lora':after[r['page_id'],r['region_id']]} for r,b in zip(rows,before)]
result={'metrics':metrics,'rows':len(rows),'pages':len(grouped),'scope':'GT crop recognition, existing reused exploratory test; not full-page accuracy','normalization':'NFC, collapse whitespace, preserve case and punctuation','production_recognizer_replayed':True,'no_training':True}
(root/'recognition-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(root/'recognition-cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2));fixed_binding()
print(json.dumps(result,ensure_ascii=False),flush=True)
