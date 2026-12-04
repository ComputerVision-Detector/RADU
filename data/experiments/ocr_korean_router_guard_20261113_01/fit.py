"""One classifier fit only. Both OCR LoRAs remain immutable."""
import os,time,random,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np
from PIL import Image
from common import ROOT,read,save,lines,guard,resource,sha
from guard_net import tiles,model,KoreanGuard
def main():
    guard();assert not (ROOT/'guard.safetensors').exists()
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
    rows=read(ROOT/'train-rows.json');arrays=[];labels=[];ids=[];over=[];start=time.perf_counter()
    for r in rows:
        with Image.open(r['image']) as im:a=tiles(np.array(im.convert('RGB')))
        if a is None:over.append(r['id']);continue
        arrays.append(a);labels.append(r['korean_label']);ids.append(r['id'])
    net=model().cuda();positive=sum(labels);weight=torch.tensor((len(labels)-positive)/positive,device='cuda');opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);history=[];step=0
    save('fit-start.json',dict(rows=len(rows),usable=len(ids),positive=positive,negative=len(ids)-positive,overflows=over,epochs=12,batch_size=32,
        lr=.001,weight_decay=.0001,loss_pos_weight=float(weight),seed=42,architecture='4 conv32/64/96/128, max+mean, per-bbox MIL max',train_ids=ids))
    for epoch in range(1,13):
        net.train();order=list(range(len(ids)));random.Random(42+epoch).shuffle(order);total=0.;t=time.perf_counter()
        for off in range(0,len(order),32):
            ix=order[off:off+32];counts=[len(arrays[i]) for i in ix];x=torch.from_numpy(np.concatenate([arrays[i] for i in ix])).cuda().float()/255.
            x=(x*torch.empty((len(x),1,1,1),device='cuda').uniform_(.75,1.25)).clamp(0,1)
            blur=torch.nn.functional.avg_pool2d(x,3,1,1);amount=torch.rand((),device='cuda')*.25;x=x*(1-amount)+blur*amount
            y=torch.tensor([labels[i] for i in ix],dtype=torch.float32,device='cuda');opt.zero_grad();p=net(x)
            logits=torch.stack([v.max() for v in torch.split(p,counts)]);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=weight)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=float(loss.detach())*len(ix);step+=1
        rec=dict(epoch=epoch,loss=total/len(ids),seconds=time.perf_counter()-t);history.append(rec);print(json.dumps(rec),flush=True)
    net.eval();net.requires_grad_(False);save_file(net.state_dict(),str(ROOT/'guard.safetensors'));save('fit-history.json',history)
    runtime=KoreanGuard(ROOT/'guard.safetensors');net.eval();x=torch.from_numpy(np.concatenate(arrays[:8])).cuda().float()/255.
    with torch.inference_mode():a=net(x);b=runtime.net(x)
    assert torch.equal(a,b)
    jobs=lines(ROOT/'validation-runtime-jobs.jsonl');t=time.perf_counter();scores=runtime.score_jobs(jobs);torch.cuda.synchronize()
    save('validation-korean-scores.json',[dict(id=j['id'],score=p) for j,p in zip(jobs,scores)])
    save('fit-receipt.json',dict(classifier_optimizer_steps=step,classifier_bbox_exposures=12*len(ids),LoRA_optimizer_steps=0,GT_edits=0,train_positive=positive,train_negative=len(ids)-positive,
        final_epoch=12,serialization_equal=True,weights_sha256=sha(ROOT/'guard.safetensors'),seconds=time.perf_counter()-start,validation_scoring_seconds=time.perf_counter()-t,resource=resource(),torch=torch.__version__,numpy=np.__version__))
    print(json.dumps(read(ROOT/'fit-receipt.json')),flush=True)
if __name__=='__main__':main()
