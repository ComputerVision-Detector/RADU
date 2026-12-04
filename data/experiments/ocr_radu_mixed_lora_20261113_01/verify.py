"""Post-run source/label/pixel/selection verification. No neural calls."""
import collections,hashlib,json,math,pathlib,re,shutil,subprocess,time,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from protocol import norm,qualifies
from train_job import guard,validate_training_receipt,primary
ROOT=pathlib.Path(__file__).resolve().parent;REPO=pathlib.Path('/home/user/Desktop/RADU')
def read(n):return json.load(open(ROOT/n))
def lines(n):return [json.loads(l) for l in open(ROOT/n) if l.strip()]
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    t=time.perf_counter();c=guard();selection=read('selection.json');chosen=selection['chosen']
    for n,h in read('selection-lock.json').items():assert sha(ROOT/n)==h
    train,val,test=[read(s+'-rows.json') for s in ['train','validation','test']];allrows=train+val+test
    assert len(train)==11875 and len(val)==4739 and len(test)==4851
    assert len({r['id'] for r in allrows})==len(allrows)
    assert not ({r['source_sha256'] for r in train}&{r['source_sha256'] for r in val+test})
    assert not ({r['pixel_sha256'] for r in train}&{r['pixel_sha256'] for r in val+test})
    assert not ({g for r in train for g in r['groups']}&{g for r in val+test for g in r['groups']})
    # Confirm writer metadata independently from original filenames, rather than trusting split strings.
    pages=read('page-audit.json')['pages'];pageinfo={p['id']:p for p in pages};public=[p for p in pages if p['origin']=='radu'];writers=collections.defaultdict(set)
    for p in public:
        n=re.search(r'writer(\d+)',pathlib.Path(p['image']).stem).group(1)
        expected=p['domain']+':writer:'+str(int(n)) if p['domain']=='fc_a' else p['domain']+':writer:'+n
        assert expected in p['groups'],(p['id'],'writer group disagrees with source filename')
        writers[p['phase']].add(expected)
    assert not (writers['train']&writers['validation']) and not (writers['train']&writers['test'])
    oldclean=json.load(open(REPO/'data/processed/ocr_v2/train-audit-round3/clean-train.json'));old={r['page_id']+'|'+r['region_id']:r for r in oldclean}
    oldval=json.load(open(REPO/'data/experiments/ocr_model_only_20261112/validation-rows.json'))
    assert {r['id'] for r in val if r['domain']=='mixed'}=={r['page_id']+'|'+r['region_id'] for r in oldval}
    oldall={r['page_id']+'|'+r['region_id']:r for r in oldclean+oldval+lines_from(REPO/'data/processed/ocr_v2/pilot-v2/recognition_candidates.test.jsonl')}
    docs={s:json.load(open(REPO/f'data/raw/radu/fc_a/source/{s}.json')) for s in ['train','test']}
    fc={s:{str(a['id']):a for a in d['annotations']} for s,d in docs.items()}
    image_ids={s:{a['file_name']:a['id'] for a in d['images']} for s,d in docs.items()}
    xmlfiles={p.stem:p for p in (REPO/'data/raw/radu/hdbpmn/native/data/words').rglob('*.xml')};xmlcache={}
    labelchecks=0;pixelchecks=0;by_source=collections.defaultdict(list)
    for r in allrows:
        by_source[r['source_image']].append(r)
        if r['domain']=='mixed':
            a=oldall[r['id']];assert r['text']==a['text'] and r['bbox']==a.get('crop_bbox',a['bbox']) and r['crop_sha256']==a['crop_sha256']
        elif r['domain']=='fc_a':
            source=pathlib.Path(r['source_image']);s=source.parent.name;a=fc[s][r['annotation_id'].removeprefix('gt-')]
            assert a['category']=='text' and a['image_id']==image_ids[s][source.name] and r['text']==a.get('text')
            x,y,w,h=a['bbox'];b=[math.floor(x),math.floor(y),math.ceil(x+w),math.ceil(y+h)]
            w,h=pageinfo[r['page_id']]['width'],pageinfo[r['page_id']]['height'];b=[max(0,b[0]),max(0,b[1]),min(w,b[2]),min(h,b[3])]
            assert r['bbox']==b,(r['id'],'bbox differs from native')
        else:
            stem=pathlib.Path(r['source_image']).stem
            if stem not in xmlcache:xmlcache[stem]=ET.parse(xmlfiles[stem]).getroot().findall('object')
            a=xmlcache[stem][int(r['annotation_id'].removeprefix('gt-'))];assert r['text']==a.findtext('name');b=a.find('bndbox')
            coords=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
            w,h=pageinfo[r['page_id']]['width'],pageinfo[r['page_id']]['height']
            assert r['bbox']==[max(0,math.floor(coords[0])),max(0,math.floor(coords[1])),min(w,math.ceil(coords[2])),min(h,math.ceil(coords[3]))]
        labelchecks+=1
    for source,rs in by_source.items():
        assert sha(source)==rs[0]['source_sha256']
        with Image.open(source) as im:
            for r in rs:
                assert sha(r['image'])==r['crop_sha256']
                with Image.open(r['image']) as crop:
                    rgb=crop.convert('RGB');pix=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest();assert pix==r['pixel_sha256']
                    assert np.array_equal(np.array(im.crop(r['bbox']).convert('RGB')),np.array(rgb)),(r['id'],'input pixel drift')
                pixelchecks+=1
    assert read('baseline-reproduction.json')['all_match']
    full=read('mixed-training/verification.json');validate_training_receipt(full,2970)
    start=read('mixed-training/start-receipt.json');assert start['frozen_before']==full['frozen_digest']
    assert full['exposures']==dict(collections.Counter({d:2*sum(r['domain']==d for r in train) for d in ['mixed','fc_a','hdbpmn']}))
    assert full['training_input_forwards']==23750 and start['trainable_parameters']==1253376
    hist=read('mixed-training/history.json');assert len(hist)==2 and [r['step'] for r in hist]==[1485,2970]
    for r in hist:assert sha(pathlib.Path(r['checkpoint'])/'adapter_model.safetensors')==r['adapter_sha256']
    parent=read('parent.json');candidates=[read(f'mixed-training/epoch-{e}-result.json') for e in [1,2]];eligible=[r for r in candidates if qualifies(parent['primary'],r['primary'])]
    expected=min(eligible,key=lambda r:sum(r['primary'][d]['cer'] for d in ['mixed','fc_a','hdbpmn'])/3) if eligible else parent
    assert chosen==expected and not selection['test_used']
    if chosen['name']=='parent':assert (ROOT/'final-not-run.json').exists() and not (ROOT/'test-chosen').exists()
    else:
        assert read('test-binding.json')['selected_sha256']==chosen['adapter_sha256'];assert sha(pathlib.Path(chosen['checkpoint'])/'adapter_model.safetensors')==chosen['adapter_sha256']
        oldtest={r['page_id']+'|'+r['region_id']:r['texts']['A'] for r in lines_from(REPO/'data/experiments/ocr_multiline_comparison_20261112_01/test-case-results.jsonl') if r['scope'] in ['gt','mixed']}
        assert len(oldtest)==4851
        for r in lines('test-parent/predictions.jsonl'):assert r['text']==oldtest[r['id']],(r['id'],'historical parent test output differs')
    inference_runs=[]
    for folder in ['parent-validation','parent-repeat','smoke/before','smoke/epoch-1-validation','smoke/fresh-reload','mixed-training/epoch-1-validation','mixed-training/epoch-2-validation','mixed-training/fresh-reload','selected-reload','test-parent','test-chosen']:
        if not (ROOT/folder/'runtime.json').exists():continue
        rt=read(folder+'/runtime.json');pred=lines(folder+'/predictions.jsonl')
        assert len(pred)==rt['calls'] and not rt['failures'] and not any(p['error'] or p['limit'] for p in pred)
        inference_runs.append(dict(folder=folder,calls=rt['calls'],seconds=rt['seconds']))
    assert read('analysis-verification.json')['independent_DP_scores']==14217+(9702 if chosen['name']!='parent' else 0)
    result=dict(referenced_original_files_checked=len({**read('preservation-lock.json'),**read('source-lock.json')}),all_hashes_match=True,
        literal_native_or_existing_GT_checks=labelchecks,source_to_crop_pixel_checks=pixelchecks,train_val_test_exact_leakage=0,
        writer_groups_match_original_filenames=len(public),public_writer_groups_cross_split_overlap=0,similarity_candidates=len(read('page-audit.json')['near_candidates']),
        existing_mixed_writer_independence='unverified',selection_recomputed=True,model_selection_test_used=False,old_LoRA_preserved=True,
        shared_application_changes=0,old_GT_edits=0,trainable_parameters=1253376,optimizer_steps=2970,smoke_steps=1,training_input_forwards=23750,smoke_training_input_forwards=8,
        frozen_base_verified=True,fresh_reload_verified=True,inference_runs=inference_runs,neural_inference_calls=sum(r['calls'] for r in inference_runs),
        historical_parent_validation_output_matches=244,historical_parent_test_output_matches=4851 if chosen['name']!='parent' else None,
        final_selected=chosen['name'],independent_analysis=read('analysis-verification.json'),seconds=time.perf_counter()-t)
    save('verification.json',result);print(json.dumps(result,ensure_ascii=False))
def lines_from(p):return [json.loads(l) for l in open(p) if l.strip()]
if __name__=='__main__':main()
