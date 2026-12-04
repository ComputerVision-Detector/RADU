"""One train-only hard-example fit; three predefined checkpoints, no OCR training."""
import os,time,random,json,collections
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np
from PIL import Image
from common import ROOT,read,save,lines,guard,resource,sha
from guard_net import tiles,model,KoreanGuard
from protocol import example_weight,stratum,balance_weights
def main():
    guard();assert not (ROOT/'fit-start.json').exists()
    import torch
    from safetensors.torch import save_file,load_file
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42);start=time.perf_counter()
    rows=read(ROOT/'train-rows.json');arrays=[]
    for r in rows:
        with Image.open(r['image']) as im:a=tiles(np.array(im.convert('RGB')))
        assert a is not None;arrays.append(a)
    old=KoreanGuard(ROOT/'previous.safetensors');oldscore=old.score_arrays(arrays);threshold=read(ROOT/'previous-policy.json')['threshold']
    derived=[example_weight(r,p,threshold) for r,p in zip(rows,oldscore)];labels=np.array([x[0] for x in derived]);groups=[stratum(r['text']) for r in rows];weights,posweight_value=balance_weights(groups,[x[1] for x in derived]);weights=np.array(weights,dtype=np.float32)
    masses={g:float(sum(float(w)*(posweight_value if g=='korean' else 1) for x,w in zip(groups,weights) if x==g)) for g in set(groups)};total_mass=sum(masses.values());fractions={g:v/total_mass for g,v in masses.items()};assert all(abs(fractions[g]-v)<1e-6 for g,v in dict(korean=.5,english_text=.25,math_code=.25).items());save('training-balance.json',dict(counts=dict(collections.Counter(groups)),effective_mass=masses,mass_fractions=fractions,pos_weight=posweight_value))
    save('training-hardness.json',[dict(id=r['id'],old_score=p,label=int(y),raw_weight=w,normalized_weight=float(z),stratum=g) for r,p,(y,w),z,g in zip(rows,oldscore,derived,weights,groups)])
    jobs=lines(ROOT/'validation-runtime-jobs.jsonl');valarrays=[]
    for j in jobs:
        with Image.open(j['image']) as im:valarrays.append(tiles(np.array(im.convert('RGB'))))
    net=model().cuda();net.load_state_dict(load_file(str(ROOT/'previous.safetensors'),device='cuda:0'));x=torch.from_numpy(np.concatenate(arrays[:8])).cuda().float()/255.
    with torch.inference_mode():assert torch.equal(net(x),old.net(x))
    del old
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001);posweight=torch.tensor(posweight_value,device='cuda');history=[];step=0
    save('fit-start.json',dict(rows=len(rows),positive=int(sum(labels)),negative=int(sum(labels==0)),train_ids=[r['id'] for r in rows],epochs=24,checkpoints=[8,16,24],seed=42,weight_counts=dict(collections.Counter(str((y,w)) for y,w in derived)),initial_logits_equal=True,weight_source='train-only hardness, normalized within Korean/English/math-code with 50/25/25 loss mass'))
    for epoch in range(1,25):
        net.train();order=list(range(len(rows)));random.Random(42+epoch).shuffle(order);loss_total=0.;t=time.perf_counter()
        for off in range(0,len(order),32):
            ix=order[off:off+32];counts=[len(arrays[i]) for i in ix];x=torch.from_numpy(np.concatenate([arrays[i] for i in ix])).cuda().float()/255.
            gamma=torch.empty((len(x),1,1,1),device='cuda').uniform_(.8,1.25);x=x.pow(gamma);x=(x*torch.empty((len(x),1,1,1),device='cuda').uniform_(.7,1.3)).clamp(0,1)
            blur=torch.nn.functional.avg_pool2d(x,3,1,1);amount=torch.rand((),device='cuda')*.25;x=x*(1-amount)+blur*amount
            y=torch.tensor(labels[ix],dtype=torch.float32,device='cuda');w=torch.tensor(weights[ix],device='cuda');opt.zero_grad();p=net(x);logits=torch.stack([v.max() for v in torch.split(p,counts)])
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=posweight,reduction='none')*w).mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();loss_total+=float(loss.detach())*len(ix);step+=1
        rec=dict(epoch=epoch,loss=loss_total/len(rows),seconds=time.perf_counter()-t);history.append(rec);print(json.dumps(rec),flush=True)
        if epoch in [8,16,24]:
            net.eval();path=ROOT/f'epoch-{epoch}.safetensors';save_file(net.state_dict(),str(path));runtime=KoreanGuard(path)
            with torch.inference_mode():assert torch.equal(net(x[:2]),runtime.net(x[:2]))
            t=time.perf_counter();scores=runtime.score_arrays(valarrays);torch.cuda.synchronize();save(f'epoch-{epoch}-validation-scores.json',[dict(id=j['id'],score=p) for j,p in zip(jobs,scores)])
            save(f'epoch-{epoch}-receipt.json',dict(weights_sha256=sha(path),validation_inputs=len(jobs),validation_seconds=time.perf_counter()-t,step=step,serialization_equal=True));del runtime
    save('fit-history.json',history);save('fit-receipt.json',dict(classifier_optimizer_steps=step,classifier_bbox_exposures=24*len(rows),LoRA_optimizer_steps=0,GT_edits=0,train_positive=int(sum(labels)),train_negative=int(sum(labels==0)),seconds=time.perf_counter()-start,resource=resource(),torch=torch.__version__,numpy=np.__version__))
if __name__=='__main__':main()
