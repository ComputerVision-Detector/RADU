"""Freeze scope, all image-only variants and GT-free neural job lists before inference."""
import hashlib
import json
import shutil
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from multiline import CONFIG,VERSION,area,intersect,pack,plan,scope,strips

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
SOURCE=REPO/'data/experiments/ocr_auto_diagnostic_review_20261112_01'
DATA=REPO/'data/processed/ocr_v2/pilot-v2'
sys.path.insert(0,str(SOURCE))
from diagnostic import transform_box
cv2.setNumThreads(2)


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(name,v):(ROOT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    started=time.perf_counter()
    if (ROOT/'frozen-manifest.json').exists():raise FileExistsError('Already frozen')
    source_hashes=read(SOURCE/'input-lock.json')['sha256']
    assert all(sha(p)==s for p,s in source_hashes.items())
    app=read(SOURCE/'application-before.json')
    assert all(sha(REPO/p)==s for p,s in app.items())
    extra={str(DATA/f):sha(DATA/f) for f in ['pages.jsonl','recognition_candidates.train.jsonl',
                   'recognition_candidates.validation.jsonl','recognition_candidates.test.jsonl']}
    source_hashes.update(extra)
    source_hashes[str(SOURCE/'all-diagnostics.jsonl')]=sha(SOURCE/'all-diagnostics.jsonl')
    save('source-lock.json',dict(sha256=source_hashes,application=app))
    mixed_pages={p['id']:p for p in rows(DATA/'pages.jsonl')}
    public_pages={p['id']:p for p in read(REPO/'data/experiments/radu_test_lora_20261112_01/pages.json')}
    validation=rows(DATA/'recognition_candidates.validation.jsonl')
    test=rows(SOURCE/'all-diagnostics.jsonl')
    assert len(test)==9401
    native=defaultdict(list)
    for pid,p in public_pages.items():
        native[pid]=[dict(id=g['region_id'],bbox=g['bbox'],text=g['text'],eligible=True) for g in p['gt']]
    eligible_mixed={(r['page_id'],r['region_id']) for r in validation+rows(DATA/'recognition_candidates.test.jsonl')}
    for pid,p in mixed_pages.items():
        native[pid]=[dict(id=g['id'],bbox=g['bbox'],text=g['text'],eligible=(pid,g['id']) in eligible_mixed) for g in p['regions']]
    pipelines={p['page_id']:p['geometric_transforms'] for p in read(SOURCE/'reconstruction.json')}
    cache={}
    for c in test:
        key=c['crop_sha256'];value=c['lora']
        assert key not in cache or cache[key]['text']==value,('Inconsistent cache',key)
        cache[key]=dict(text=value,provenance='stored-singleton-v1',source_case_id=c['id'])
    save('baseline-cache.json',cache)
    all_cases=[];jobs={};method_counts=Counter();split_counts=Counter();reason_counts=Counter()
    (ROOT/'variants').mkdir()
    for c in test:c['phase']='test'
    for r in validation:
        test.append(dict(id='validation|'+r['page_id']+'|'+r['region_id'],dataset='mixed',
             page_id=r['page_id'],region_id=r['region_id'],phase='validation',scope='validation',unit='text_line',
             bbox=r.get('crop_bbox',r['bbox']),original_bbox=r['bbox'],crop_path=str(DATA/r['image']),
             crop_sha256=r['crop_sha256'],reference=r['text'],lora=None,source_image=mixed_pages[r['page_id']]['image'],
             source_sha256=r['source_sha256'],coordinate_space='original'))
    for index,c in enumerate(test):
        image_path=Path(c['crop_path']);assert sha(image_path)==c['crop_sha256']
        source_hashes[str(image_path)]=c['crop_sha256']
        with Image.open(image_path) as im:a=np.array(im.convert('RGB'))
        p=plan(a);phase=c['phase'];is_native=c['scope'] in ['gt','mixed','validation']
        eval_ref=None;scope_risks=[];targets=[]
        native_items=native[c['page_id']]
        if c['coordinate_space']=='processed':
            native_items=[dict(g,bbox=transform_box(g['bbox'],pipelines[c['page_id']])) for g in native_items]
        if is_native:
            eval_ref=c['reference'];scope_kind='native_gt'
            for g in native_items:
                if g['id']!=c['region_id'] and area(intersect(c['bbox'],g['bbox']))/max(1,area(g['bbox']))>=.1:
                    scope_risks.append('neighbor_GT_overlap:'+g['id'])
            if c['id']=='mixed|hf-0013|hf-0013-line-0019':scope_risks.append('human_confirmed_extra_line_scope')
            if (c['page_id'],c['region_id'])==('fc_a:writer13_12','gt-242022'):scope_risks.append('human_operator_transcription_unresolved')
        else:
            scope_kind=scope(c['bbox'],native_items)
            substantial=[g for g in native_items if area(intersect(c['bbox'],g['bbox']))/max(1,area(g['bbox']))>=.1]
            if scope_kind=='complete_single_gt' and substantial[0]['eligible']:
                g=substantial[0]
                if (c['page_id'],g['id'])!=('fc_a:writer13_12','gt-242022'):
                    eval_ref=g['text']
                else:scope_risks.append('human_operator_transcription_unresolved')
            if c['dataset']=='hdbpmn':
                targets=[g['text'] for g in native_items if g['eligible'] and area(intersect(c['bbox'],g['bbox']))/max(1,area(g['bbox']))>=.95]
        variants={'A':[c['crop_sha256']]}
        image_index={c['crop_sha256']:str(image_path)}
        if p['rows']>1:
            parts=strips(a,p['bounds'])
            assert np.array_equal(np.concatenate(parts,axis=0),a),c['id']
            bkeys=[]
            for number,part in enumerate(parts):
                temp=ROOT/'variants'/f'tmp-{number}.png';Image.fromarray(part).save(temp);key=sha(temp)
                target=ROOT/'variants'/(key+'.png')
                if not target.exists():temp.rename(target)
                else:temp.unlink()
                image_index[key]=str(target);bkeys.append(key)
            border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]],axis=0)
            background=np.median(border,axis=0).astype('uint8')
            gap=max(4,int(max(x.shape[0] for x in parts)*.15))
            packed=pack(parts,gap=gap,background=background)
            temp=ROOT/'variants'/'tmp-packed.png';Image.fromarray(packed).save(temp);key=sha(temp)
            target=ROOT/'variants'/(key+'.png')
            if not target.exists():temp.rename(target)
            else:temp.unlink()
            image_index[key]=str(target);variants.update(B=bkeys,C=[key])
        else:variants.update(B=variants['A'],C=variants['A'])
        for method,keys in variants.items():
            method_counts[phase+'|'+method]+=len(keys)
            for key in keys:
                if key not in cache:
                    job=jobs.setdefault(key,dict(job_id=key,image=image_index[key],crop_sha256=key,phase=phase))
                    # Validation jobs run first; shared inputs will already be available on test.
                    if phase=='validation':job['phase']='validation'
        risk=bool(scope_risks)
        row=dict(id=c['id'],phase=phase,dataset=c['dataset'],page_id=c['page_id'],region_id=c['region_id'],
            scope=c['scope'],scope_kind=scope_kind,unit=c.get('unit','detected_line'),
            bbox=c['bbox'],coordinate_space=c['coordinate_space'],source_image=c['source_image'],
            source_sha256=c['source_sha256'],crop_path=str(image_path),crop_sha256=c['crop_sha256'],
            original_reference=c.get('reference'),evaluation_reference=eval_ref,
            scope_risks=scope_risks,scope_clean=not risk,word_targets=targets,
            segmentation=p,variants=variants,image_index=image_index)
        all_cases.append(row)
        split_counts[phase+'|'+c['dataset']+'|'+str(p['rows'])]+=1;reason_counts[p['reason']]+=1
        if (index+1)%2000==0:print('prepared',index+1,flush=True)
    # Sentinel inputs are formal baseline checks from the same approved test cases.
    anchors=['mixed|hf-0008|hf-0008-line-0010','gt|fc_a:writer30_7|gt-95004',
             'det|hdbpmn:ex07_writer0096|det-0017','mixed|hf-0013|hf-0013-line-0019']
    sentinel=[next(c for c in all_cases if c['id']==key) for key in anchors]
    for ds in ['fc_a','hdbpmn']:
        sentinel.extend([next(c for c in all_cases if c['dataset']==ds and c['scope']==sc) for sc in ['gt','det']])
    save('sentinels.json',[dict(job_id=c['crop_sha256'],image=c['crop_path'],expected=cache[c['crop_sha256']]['text'],case_id=c['id']) for c in sentinel])
    save('cases.json',all_cases)
    for phase in ['validation','test']:
        with (ROOT/(phase+'-model-inputs.jsonl')).open('w') as f:
            for job in sorted(jobs.values(),key=lambda x:x['job_id']):
                if job['phase']==phase:f.write(json.dumps(job)+'\n')
    counts=dict(Counter(j['phase'] for j in jobs.values()));count=len(jobs)+len(sentinel)
    seconds=20+count*.07
    summary=dict(cases=len(all_cases),validation_cases=297,test_cases=9401,
       unique_new_inputs=counts,baseline_sentinel_calls=len(sentinel),expected_neural_calls=count,
       method_logical_input_counts=dict(method_counts),segmentation_counts=dict(split_counts),fallback_reasons=dict(reason_counts),
       estimated_inference_minutes=round(seconds/60,2),estimated_total_minutes=round((seconds+120)/60,2),
       disk_generated_MiB=round(sum(p.stat().st_size for p in (ROOT/'variants').iterdir())/2**20,2),
       scope_counts=dict(Counter(c['phase']+'|'+c['scope']+'|'+c['scope_kind']+'|'+('risk' if c['scope_risks'] else 'clean') for c in all_cases)),
       wall_seconds=round(time.perf_counter()-started,2))
    save('preparation-summary.json',summary)
    save('source-lock.json',dict(sha256=source_hashes,application=app))
    binding=read(REPO/'configs/ocr_lora_backend.lock.json')
    for path,expected in binding['files'].items():assert sha(REPO/path)==expected
    save('protocol.json',dict(methods={'A':'fixed LoRA whole crop','B':'lossless horizontal strips read independently in order',
       'C':'same strips packed horizontally, single call'},segmentation_version=VERSION,segmentation_config=CONFIG,
       inference=binding['inference'],adapter=binding['adapter'],model=binding['model'],
       metadata_scope='original GT is frozen; only evaluation eligibility changes; new inputs contain no GT text',
       adoption='validation clean CER >=0.5pp reduction and exact nondecrease; selected candidate must repeat >=0.5pp on clean mixed test with page-bootstrap CI below zero',
       expected=summary))
    frozen={str(p.relative_to(ROOT)):sha(p) for p in ROOT.iterdir() if p.is_file() and p.suffix!='.log' and p.name not in ['frozen-manifest.json']}
    frozen.update({str(p.relative_to(REPO)):expected for path,expected in binding['files'].items() for p in [REPO/path]})
    save('frozen-manifest.json',frozen)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
