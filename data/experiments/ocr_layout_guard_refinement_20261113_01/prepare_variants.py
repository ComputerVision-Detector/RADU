"""Materialize fixed image-only line variants; reference fields remain evaluation-only."""
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from layout import CONFIG,VERSION,propose

ROOT=Path(__file__).resolve().parent
CANDIDATES={'I':{'scale':2,'mode':'independent'},'P':{'scale':2,'mode':'packed'}}


def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,v):(ROOT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def store_image(rgb):
    folder=ROOT/'variants';folder.mkdir(exist_ok=True)
    temp=folder/'new.tmp.png';Image.fromarray(rgb).save(temp);key=sha(temp);target=folder/(key+'.png')
    if not target.exists():temp.rename(target)
    else:temp.unlink()
    return key,str(target)


def pack(parts,background):
    height=max(p.shape[0] for p in parts);gap=max(4,int(height*.15))
    width=sum(p.shape[1] for p in parts)+gap*(len(parts)-1)
    out=np.empty((height,width,3),np.uint8);out[:]=background;offset=0
    for p in parts:
        h,w=p.shape[:2];top=(height-h)//2;out[top:top+h,offset:offset+w]=p;offset+=w+gap
    return out


def main(phase):
    if (ROOT/(phase+'-cases.json')).exists():raise FileExistsError('Inputs already prepared')
    started=time.perf_counter();cache=read('prediction-cache.json')
    pred=ROOT/'validation.predictions.jsonl'
    if phase=='test' and pred.exists():
        for x in rows(pred.name):cache[x['job_id']]=x
    corpus=[c for c in read('corpus-source.json') if c['phase']==phase]
    detections={(d['job_id'],d['scale']):d for d in rows(phase+'-detections.jsonl')}
    candidates=CANDIDATES if phase=='validation' else {'NEW':read('validation-decision.json')['chosen_new']}
    output=[];jobs={};stats=Counter();model_counts=Counter();failures=[]
    for c in corpus:
        with Image.open(c['crop_path']) as im:rgb=np.array(im.convert('RGB'))
        assert sha(c['crop_path'])==c['crop_sha256']
        plans={};variants={'A':[c['crop_sha256']]};images={c['crop_sha256']:c['crop_path']}
        for candidate,config in candidates.items():
            scale=config['scale']
            if str(scale) not in plans:plans[str(scale)]=propose(rgb,detections[c['crop_sha256'],scale])
            p=plans[str(scale)];keys=variants['A']
            if p['action']=='split':
                parts=[rgb[b[1]:b[3],b[0]:b[2]].copy() for b in p['boxes']]
                if any(part.shape[0]<6 or part.shape[1]/part.shape[0]>40 for part in parts):
                    stats[candidate+'|thin_or_wide_patch_fallback']+=1
                elif config['mode']=='independent':
                    keys=[]
                    for part in parts:
                        key,path=store_image(part);images[key]=path;keys.append(key)
                else:
                    border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]])
                    packed=pack(parts,np.median(border,axis=0).astype('uint8'))
                    if packed.shape[1]/packed.shape[0]>CONFIG['max_packed_aspect']:
                        stats[candidate+'|packed_aspect_fallback']+=1
                    else:key,path=store_image(packed);images[key]=path;keys=[key]
            variants[candidate]=keys
            stats[candidate+'|'+p['reason']]+=1
            if keys!=variants['A']:stats[candidate+'|intervened']+=1
            model_counts[candidate]+=len(keys)
            for key in keys:
                if key not in cache:jobs.setdefault(key,dict(job_id=key,image=images[key],crop_sha256=key,phase=phase))
        fields=['id','phase','dataset','page_id','region_id','scope','scope_kind','unit','bbox','coordinate_space',
                'source_image','source_sha256','crop_path','crop_sha256','original_reference','evaluation_reference',
                'scope_risks','scope_clean','word_targets']
        for key in variants['A']:
            if key not in cache:jobs.setdefault(key,dict(job_id=key,image=images[key],crop_sha256=key,phase=phase))
        output.append(dict({k:c[k] for k in fields},plans=plans,variants=variants,image_index=images))
    save(phase+'-cases.json',output)
    (ROOT/(phase+'-model-inputs.jsonl')).write_text(''.join(json.dumps(j)+'\n' for j in sorted(jobs.values(),key=lambda j:j['job_id'])))
    summary=dict(phase=phase,cases=len(output),unique_new_recognizer_inputs=len(jobs),candidates=candidates,
       intervention_and_fallbacks=dict(stats),logical_calls=dict(model_counts),support_config=CONFIG,
       version=VERSION,seconds=round(time.perf_counter()-started,3),gt_used_for_proposals=False)
    save(phase+'-preparation.json',summary)
    if phase=='test':
        names=['PLAN.md','layout.py','roi_detect.py','prepare_variants.py','infer.py','evaluate.py',
               'validation-decision.json','selection-lock.json','test-cases.json','test-model-inputs.jsonl',
               'baseline-cache.json','sentinels.json']
        save('test-lock.json',{n:sha(ROOT/n) for n in names})
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test']);main(p.parse_args().phase)
