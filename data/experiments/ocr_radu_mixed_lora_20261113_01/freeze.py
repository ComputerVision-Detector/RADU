"""CPU-only processor budget audit; freeze training data before any optimizer step."""
import collections,hashlib,json,os,pathlib,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
REPO=pathlib.Path('/home/user/Desktop/RADU');sys.path.insert(0,str(REPO))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
from train_job import sha,save,read
from protocol import domain_weights
def main():
    if (ROOT/'data-lock.json').exists():raise FileExistsError('data already frozen')
    import torch
    from transformers import AutoProcessor
    from src.training.ocr_vl_lora import encode
    torch.set_num_threads(2);t=time.perf_counter();c=read(REPO/'configs/ocr_v2_vl_lora.json')
    c.update(model=str(REPO/c['model']),dataset=str(ROOT),generation_batch_size=1)
    proc=AutoProcessor.from_pretrained(c['model'],local_files_only=True);proc.tokenizer.padding_side='right'
    source=read(ROOT/'rows-before-length-audit.json');training=[r for r in source if r['phase']=='train'];kept=[];held=[];maxlen=0
    for i,r in enumerate(training,1):
        try:
            b=encode(proc,[r],c,True);n=int(b['attention_mask'].sum());maxlen=max(maxlen,n)
            assert (b['labels']!=-100).any();del b;kept.append(r)
        except ValueError as e:
            if 'sequence budget exceeded' not in str(e):raise
            held.append(dict(r,hold_reasons=['processor_sequence_budget_768']))
        if i%1000==0 or i==len(training):print(json.dumps(dict(processor_audit=i,total=len(training),held=len(held),seconds=time.perf_counter()-t)),flush=True)
    val=[r for r in source if r['phase']=='validation'];test=[r for r in source if r['phase']=='test']
    assert len({r['id'] for r in source})==len(source),'duplicate global case IDs'
    assert not ({r['pixel_sha256'] for r in kept}&{r['pixel_sha256'] for r in val+test})
    assert not ({r['source_sha256'] for r in kept}&{r['source_sha256'] for r in val+test})
    counts=dict(collections.Counter(r['domain'] for r in kept));weights=domain_weights(counts)
    for name,rs in [('train',kept),('validation',val),('test',test)]:save(name+'-rows.json',rs)
    save('length-held-train.json',held)
    config=dict(model=c['model'],dataset=str(ROOT),device='cuda:0',prompt='OCR:',min_pixels=112896,max_pixels=200704,max_sequence=768,max_new_tokens=128,generation_batch_size=1,seed=42,
        parent=str(REPO/'data/experiments/ocr_v2_vl_lora/train/best-adapter'),parent_sha256='ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5',
        train=dict(epochs=2,learning_rate=1e-5,weight_decay=.01,batch_size=2,accumulation=4,warmup_steps=10,clip=1.,domain_weights=weights,domain_expected_mass=dict(mixed=.5,fc_a=.25,hdbpmn=.25),seed=42))
    save('config.json',config)
    for name,rs in [('validation',val),('test',test)]:
        (ROOT/(name+'-inference-inputs.jsonl')).write_text(''.join(json.dumps(dict(id=r['id'],image=r['image'],crop_sha256=r['crop_sha256']))+'\n' for r in rs))
    names=['PLAN.md','protocol.py','audit.py','freeze.py','train_job.py','test_protocol.py','test_training.py','train-rows.json','validation-rows.json','test-rows.json','config.json','source-lock.json','preservation-lock.json','page-audit.json','crop-duplicates.json','validation-inference-inputs.jsonl','test-inference-inputs.jsonl']
    save('data-lock.json',{n:sha(ROOT/n) for n in names})
    trainsteps=2*((len(kept)+7)//8);v=len(val);te=len(test)
    estimate=dict(optimizer_steps=trainsteps,training_inputs=2*len(kept),baseline_validation_inferences=v,epoch_validation_inferences=2*v,
       conditional_test_inferences=2*te,smoke_steps=1,smoke_training_inputs=8,
       expected_seconds=dict(training=trainsteps*.45,validation=3*v*.07,conditional_test=2*te*.07,preparation_report_verify_io=300),
       note='initial RTX4090 estimate from prior same-model runs, not a reservation or throughput guarantee; update with measured progress')
    save('work-estimate.json',estimate)
    result=dict(train_by_domain=counts,train_pages=len({r['page_id'] for r in kept}),domain_weights=weights,
        validation_by_domain=dict(collections.Counter(r['domain'] for r in val)),test_by_domain=dict(collections.Counter(r['domain'] for r in test)),
        length_held=len(held),max_training_sequence=maxlen,processor_seconds=time.perf_counter()-t,estimate=estimate)
    save('preparation.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
