"""Grouped split, LoRA training and paired held-out evaluation of page transcription.

This does NOT train spotting geometry or the existing ID-based Hybrid reviewer.
Test images/answers are excluded from gradient updates and checkpoint selection.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.training-deps'))
DEFAULT=ROOT/'data/training/shared146_v1'
LABELS=ROOT/'data/benchmark/shared_labels_20261023'
PROMPTS={
 'paddle':'OCR:',
 'qwen':'이미지의 한국어·영어 손글씨를 읽는 순서대로 그대로 전사하세요. 요약·해설·번역은 하지 마세요. 수식은 LaTeX로 표현하고 원문의 줄바꿈을 유지하세요. 전사 텍스트만 출력하세요.'}
MODEL_PATHS={'paddle':ROOT/'models/vision_language/PaddleOCR-VL-1.6',
             'qwen':ROOT/'models/vision_language/Qwen2.5-VL-7B-Instruct'}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def convert(value):
        if isinstance(value,set):return sorted(value)
        raise TypeError(f'Cannot serialize {type(value).__name__}')
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=convert));tmp.replace(p)


def prepare(out):
    """Group five consecutive catalog pages; union exact/near image duplicates."""
    import numpy as np
    from scipy.fft import dctn
    from PIL import Image,ImageOps
    out=Path(out)
    if (out/'split.json').exists():
        validate_split(out);print('Reusing fixed split',flush=True);return
    manifest=read(LABELS/'manifest.json');refs=read(LABELS/'hybridocr-references.json')
    texts={s['id']:s for s in refs['samples']};samples=[];hashes={}
    for sample in manifest['samples']:
        image=(LABELS/sample['image']).resolve();assert sha(image)==sample['sha256']
        with Image.open(image) as im:
            gray=np.array(ImageOps.exif_transpose(im).convert('L').resize((32,32)),dtype=float)
        matrix=dctn(gray,type=2,norm='ortho')[:8,:8].ravel()[1:]
        bits=matrix>np.median(matrix);hashes[sample['id']]=bits
        catalog_row=sample.get('global_row',int(sample['id'].split('-')[1]))
        samples.append({'id':sample['id'],'image':str(image.relative_to(ROOT)),
            'sha256':sample['sha256'],'global_row':catalog_row,
            'block':catalog_row//5,'text':texts[sample['id']]['text'],
            'annotator':texts[sample['id']].get('annotator',''),'notes':texts[sample['id']].get('notes','')})
    blocks=sorted({s['block'] for s in samples});parent={b:b for b in blocks}
    def find(b):
        while parent[b]!=b:parent[b]=parent[parent[b]];b=parent[b]
        return b
    duplicate_pairs=[]
    for index,a in enumerate(samples):
        for b in samples[index+1:]:
            distance=int(np.count_nonzero(hashes[a['id']]!=hashes[b['id']]))
            if a['sha256']==b['sha256'] or distance<=4:
                parent[find(b['block'])]=find(a['block'])
                duplicate_pairs.append({'a':a['id'],'b':b['id'],'phash_distance':distance})
    groups=sorted({find(b) for b in blocks});random.Random(20261024).shuffle(groups)
    n=len(groups);nt=max(1,round(n*.15));nv=max(1,round(n*.15))
    partitions={g:('test' if i<nt else 'validation' if i<nt+nv else 'train') for i,g in enumerate(groups)}
    for s in samples:s['group']=f'block-{find(s["block"]):03d}';s['split']=partitions[find(s['block'])]
    plan={'version':1,'seed':20261024,'label_sha256':sha(LABELS/'hybridocr-references.json'),
      'grouping':'global_row // 5 blocks; union exact PNG or 63-bit perceptual hash Hamming distance <=4',
      'limitations':['Annotator is not known to be the handwriting author; blocks are a proxy, not verified writer/notebook separation.',
                    'All 146 labels were used in earlier exploratory diagnostics; this is a frozen training holdout, not a previously unseen external test.',
                    'Near-duplicate detection is heuristic and may miss related pages across distant blocks.',
                    'Full-page labels have inconsistent omitted-region and formula conventions; no automatic label rewriting.'],
      'groups':len(groups),'counts':dict(Counter(s['split'] for s in samples)),
      'near_duplicate_pairs':duplicate_pairs,'samples':samples,
      'protocol':{'epochs':3,'learning_rate':1e-4,'batch_size':1,'gradient_accumulation':4,
        'lora_rank':16,'lora_alpha':32,'lora_dropout':.05,'vision_encoder':'frozen',
        'paddle_precision':'bfloat16 LoRA','qwen_precision':'NF4 double-quantized QLoRA, BF16 compute',
        'paddle_max_pixels':602112,'qwen_max_pixels':1605632,'max_new_tokens':3072,
        'checkpoint_selection':'minimum validation teacher-forced token NLL across epochs; never test CER',
        'prompts':PROMPTS,'test_decoding':'greedy, do_sample=False; same prompt/resolution/precision before and after per model'}}
    save(out/'split.json',plan);validate_split(out)
    print(json.dumps({k:plan[k] for k in ['groups','counts','near_duplicate_pairs','limitations']},ensure_ascii=False,indent=2),flush=True)


def validate_split(out):
    plan=read(Path(out)/'split.json');ids=[s['id'] for s in plan['samples']]
    assert len(ids)==146 and len(set(ids))==146
    groups={}
    for s in plan['samples']:
        assert s['split'] in {'train','validation','test'}
        assert groups.setdefault(s['group'],s['split'])==s['split']
        assert sha(ROOT/s['image'])==s['sha256']
    assert plan['label_sha256']==sha(LABELS/'hybridocr-references.json')
    return plan


def load_model(kind,adapter=None,train=False):
    import torch
    from transformers import AutoProcessor,PaddleOCRVLForConditionalGeneration,Qwen2_5_VLForConditionalGeneration,BitsAndBytesConfig
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required; refusing CPU training fallback')
    path=MODEL_PATHS[kind]
    max_pixels=602112 if kind=='paddle' else 1605632
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False,
        min_pixels=112896 if kind=='paddle' else 256*28*28,max_pixels=max_pixels)
    cls=PaddleOCRVLForConditionalGeneration if kind=='paddle' else Qwen2_5_VLForConditionalGeneration
    kwargs={'dtype':torch.bfloat16,'device_map':{'':'cuda:0'},'local_files_only':True,'attn_implementation':'sdpa'}
    if kind=='qwen':kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model,info=cls.from_pretrained(path,output_loading_info=True,**kwargs)
    # Never train a model that silently initialized incompatible checkpoint weights.
    if info.get('missing_keys') or info.get('mismatched_keys'):
        raise RuntimeError(f'Incompatible pretrained checkpoint: {info}')
    if train:
        from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
        if kind=='qwen':model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
        else:
            model.requires_grad_(False)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.enable_input_require_grads()
        names=[name for name,_ in model.named_modules() if '.language_model.layers.' in name and name.rsplit('.',1)[-1] in {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}]
        if not names:raise RuntimeError('No language-only LoRA targets found')
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=names))
        model.config.use_cache=False;model.print_trainable_parameters()
        if any(p.requires_grad for n,p in model.named_parameters() if '.visual.' in n):raise RuntimeError('Vision encoder must remain frozen')
    elif adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
    model.train(train)
    return model,processor,info


def encode(processor,sample,kind,answer=True):
    from PIL import Image,ImageOps
    import torch
    with Image.open(ROOT/sample['image']) as source:im=ImageOps.exif_transpose(source).convert('RGB')
    messages=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':PROMPTS[kind]}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    if answer:
        full=processor.apply_chat_template(messages+[{'role':'assistant','content':[{'type':'text','text':sample['text']}]}],tokenize=False,add_generation_prompt=False)
    else:full=prompt
    batch=processor(text=[full],images=[im],return_tensors='pt',padding=False)
    if answer:
        before=processor(text=[prompt],images=[im],return_tensors='pt',padding=False)
        count=before['input_ids'].shape[1]
        assert torch.equal(before['input_ids'][0],batch['input_ids'][0,:count]),'Chat template prompt prefix mismatch'
        labels=batch['input_ids'].clone();labels[:,:count]=-100
        if not (labels!=-100).any():raise RuntimeError('No supervised response tokens')
        batch['labels']=labels
    # No token truncation: image markers and response targets stay intact.
    if batch['input_ids'].shape[1]>12000:raise RuntimeError('Unexpected long sample; no silent truncation')
    return batch


def to_device(batch):
    import torch
    return {k:v.to('cuda',dtype=torch.bfloat16) if v.is_floating_point() else v.to('cuda') for k,v in batch.items()}


def cache_batches(processor,samples,kind):
    # CPU-preprocessed batches for one model; never persisted with hidden labels in predictions.
    return [(sample,encode(processor,sample,kind)) for sample in samples]


def validation_loss(model,batches):
    import torch
    model.eval();total=0.;tokens=0
    with torch.inference_mode():
        for sample,batch in batches:
            count=int((batch['labels'][:,1:]!=-100).sum());device=to_device(batch)
            loss=model(**device,use_cache=False).loss
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite validation loss')
            total+=float(loss)*count;tokens+=count;del device,loss
    model.train();return total/tokens


def train(kind,out,smoke=False):
    import torch
    from transformers import set_seed,get_cosine_schedule_with_warmup
    out=Path(out);plan=validate_split(out);folder=out/kind/('smoke' if smoke else 'training')
    if (folder/'finished.json').exists():print(f'{kind}: training already complete',flush=True);return
    if folder.exists() and (folder/'history.json').exists():raise RuntimeError('Interrupted training retained. Choose a new experiment instead of silently overwriting.')
    folder.mkdir(parents=True,exist_ok=True);set_seed(20261024)
    model,processor,load_info=load_model(kind,train=True)
    training=[s for s in plan['samples'] if s['split']=='train'];validation=[s for s in plan['samples'] if s['split']=='validation']
    if smoke:training=training[:1];validation=validation[:1]
    print(f'{kind}: encoding train={len(training)}, validation={len(validation)}; no test access',flush=True)
    batches=cache_batches(processor,training,kind);val_batches=cache_batches(processor,validation,kind)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
    accumulation=1 if smoke else 4;epochs=1 if smoke else 3
    steps=math.ceil(len(batches)/accumulation)*epochs
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,round(steps*.1)),steps)
    history={'kind':kind,'split_sha256':sha(out/'split.json'),'protocol':plan['protocol'],
        'source_sha256':sha(__file__),'model_config_sha256':sha(MODEL_PATHS[kind]/'config.json'),
        'loading_info':{k:v for k,v in load_info.items() if k!='error_msgs'},
        'train_samples':len(training),'validation_samples':len(validation),
        'trainable_parameters':sum(p.numel() for p in params),
        'packages':{x:importlib.metadata.version(x) for x in ['torch','transformers','peft','bitsandbytes','accelerate']},
        'epochs':[],'optimizer_steps':[]}
    started=time.perf_counter();best=float('inf');step=0;torch.cuda.reset_peak_memory_stats()
    for epoch in range(epochs):
        order=list(range(len(batches)));random.Random(20261024+epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True);loss_sum=0.
        for index,which in enumerate(order):
            sample,batch=batches[which];device=to_device(batch)
            loss=model(**device,use_cache=False).loss
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {sample["id"]}')
            value=float(loss.detach());loss_sum+=value
            group_start=(index//accumulation)*accumulation;denominator=min(accumulation,len(order)-group_start)
            (loss/denominator).backward();del device,loss
            if (index+1)%accumulation==0 or index+1==len(order):
                norm=torch.nn.utils.clip_grad_norm_(params,1.)
                if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradients')
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step+=1
                record={'step':step,'epoch':epoch+1,'seen':index+1,'loss':value,'grad_norm':float(norm),'lr':scheduler.get_last_lr()[0]}
                history['optimizer_steps'].append(record)
                print(f'{kind} epoch {epoch+1}/{epochs} sample {index+1}/{len(order)} step {step}/{steps} loss={value:.4f}',flush=True)
                save(folder/'history.json',history)
        nll=validation_loss(model,val_batches)
        item={'epoch':epoch+1,'train_loss_page_mean':loss_sum/len(batches),'validation_token_nll':nll}
        history['epochs'].append(item)
        if nll<best:
            best=nll;history['best_epoch']=epoch+1;history['best_validation_token_nll']=best
            model.save_pretrained(folder/'best_adapter',safe_serialization=True);processor.save_pretrained(folder/'best_adapter')
        save(folder/'history.json',history);print(f'{kind} validation: {item}',flush=True)
    history['wall_seconds']=time.perf_counter()-started;history['peak_allocated_mib']=torch.cuda.max_memory_allocated()/1024**2
    save(folder/'history.json',history);save(folder/'finished.json',{'best_epoch':history['best_epoch'],'wall_seconds':history['wall_seconds'],'smoke':smoke})
    print(f'{kind}: complete; best epoch={history["best_epoch"]}',flush=True)


def evaluate(kind,out,tuned=False):
    import torch
    from transformers import set_seed
    from src.evaluation.ocr_metrics import score,aggregate
    out=Path(out);plan=validate_split(out);set_seed(20261024)
    name='tuned' if tuned else 'base';path=out/kind/f'{name}_test.json'
    adapter=out/kind/'training/best_adapter' if tuned else None
    if tuned and not (out/kind/'training/finished.json').exists():raise RuntimeError('Finish training and select checkpoint before test evaluation')
    result=read(path) if path.exists() else {'kind':kind,'condition':name,'split_sha256':sha(out/'split.json'),'source_sha256':sha(__file__),'prompt':PROMPTS[kind],'samples':[]}
    if result['split_sha256']!=sha(out/'split.json'):raise RuntimeError('Split changed')
    test=[s for s in plan['samples'] if s['split']=='test'];done={s['id'] for s in result['samples']}
    if done=={s['id'] for s in test}:print(f'{kind} {name}: already evaluated',flush=True);return
    model,processor,info=load_model(kind,adapter=adapter);model.eval()
    model.config.use_cache=True
    for index,sample in enumerate(test,1):
        if sample['id'] in done:continue
        print(f'{kind} {name} test {index}/{len(test)} {sample["id"]}',flush=True)
        batch=to_device(encode(processor,sample,kind,answer=False));torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        record={'id':sample['id']}
        try:
            with torch.inference_mode():tokens=model.generate(**batch,max_new_tokens=3072,do_sample=False,use_cache=True)
            torch.cuda.synchronize();generated=tokens[0,batch['input_ids'].shape[1]:]
            text=processor.tokenizer.decode(generated,skip_special_tokens=True)
            eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos or []
            truncated=not len(generated) or int(generated[-1]) not in eos
            record.update(status='truncated' if truncated else 'ok',prediction=text,score=score(sample['text'],text),generated_tokens=len(generated),seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        except Exception as exc:
            record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        result['samples'].append(record);save(path,result);del batch
    # Truncated raw text is retained/scored but never counted as a successful output.
    result['all_available_text_metrics']=aggregate([s['score'] for s in result['samples'] if 'score' in s])
    result['status_counts']=dict(Counter(s['status'] for s in result['samples']))
    save(path,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','smoke','train','evaluate','pipeline']);parser.add_argument('--model',choices=['paddle','qwen']);parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--tuned',action='store_true');args=parser.parse_args()
    if args.command=='pipeline':
        from src.training.run_finetune_experiment import main as run_pipeline
        run_pipeline()
    elif args.command=='prepare':prepare(args.output)
    elif args.command in ['smoke','train']:train(args.model,args.output,smoke=args.command=='smoke')
    else:evaluate(args.model,args.output,tuned=args.tuned)


if __name__=='__main__':main()
