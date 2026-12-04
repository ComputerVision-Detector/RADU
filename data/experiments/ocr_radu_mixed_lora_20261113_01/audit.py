"""Recover immutable native OCR labels; audit page/crop leakage without neural calls."""
import collections,hashlib,json,math,pathlib,shutil,sys,time,xml.etree.ElementTree as ET
import cv2,numpy as np
from PIL import Image
from protocol import norm,fc_regions,box_reason,overlaps_neighbor,unique_annotation
ROOT=pathlib.Path(__file__).resolve().parent
REPO=pathlib.Path('/home/user/Desktop/RADU')
OLD=REPO/'data/processed/ocr_v2/pilot-v2'
cv2.setNumThreads(2)
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.load(open(p))
def rows(p):return [json.loads(l) for l in open(p) if l.strip()]
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def image_info(path):
    with Image.open(path) as im:
        rgb=im.convert('RGB');pixel=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        small=np.array(rgb.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype='float32');d=cv2.dct(small)[:8,:8].ravel();bits=d>np.median(d[1:]);bits[0]=False
        return dict(width=rgb.width,height=rgb.height,pixel_sha256=pixel,phash=f'{int.from_bytes(np.packbits(bits).tobytes(),"big"):016x}')
def snapshot():
    previous=read(REPO/'data/experiments/ocr_layout_guard_refinement_20261113_01/source-lock.json');hashes={}
    for path,h in previous['sha256'].items():
        assert sha(path)==h,('old source drift',path);hashes[path]=h
    for k in ['application','detector_files']:
        for path,h in previous[k].items():
            p=REPO/path if k=='application' else pathlib.Path(path);assert sha(p)==h,('shared drift',str(p));hashes[str(p)]=h
    extras=[REPO/'data/processed/ocr_v2/train-audit-round3/clean-train.json',REPO/'data/experiments/ocr_model_only_20261112/train-rows.json',REPO/'data/experiments/ocr_model_only_20261112/validation-rows.json',OLD/'pages.jsonl',OLD/'recognition_candidates.validation.jsonl',OLD/'recognition_candidates.test.jsonl',REPO/'configs/ocr_v2_vl_lora.json']
    extras+=list((REPO/'data/experiments/ocr_v2_vl_lora/train/best-adapter').glob('*'))+list((REPO/'models/vision_language/PaddleOCR-VL-1.6').glob('*'))
    for p in extras:
        if p.is_file():hashes[str(p)]=sha(p)
    save('preservation-lock.json',hashes);return hashes
def main():
    start=time.perf_counter()
    if (ROOT/'audit.json').exists():raise FileExistsError('audit already completed')
    assert shutil.disk_usage(ROOT).free>8*2**30
    hashes=snapshot();manifests={};pages=[]
    for s in ['train','validation','test']:
        f=REPO/f'data/processed/radu/{s}.jsonl';hashes[str(f)]=sha(f);rs=rows(f);manifests[s]=rs
        for r in rs:
            assert r['split']==s and sha(r['image'])==r['image_sha256'];hashes[r['image']]=r['image_sha256']
            pages.append(dict(id=r['id'],domain=r['dataset'],phase=s,image=r['image'],source_sha256=r['image_sha256'],groups=r['groups'],origin='radu',**image_info(r['image'])))
    oldpages=rows(OLD/'pages.jsonl')
    for r in oldpages:
        assert sha(r['image'])==r['source_sha256'];hashes[r['image']]=r['source_sha256']
        pages.append(dict(id=r['id'],domain='mixed',phase=r['split'],image=r['image'],source_sha256=r['source_sha256'],groups=[],origin='existing',**image_info(r['image'])))
    overlaps=[];near=[];blocked=set();withintrain_duplicates=[]
    for i,a in enumerate(pages):
        for b in pages[i+1:]:
            equal=a['source_sha256']==b['source_sha256'] or a['pixel_sha256']==b['pixel_sha256']
            group=set(a['groups'])&set(b['groups'])
            cross=a['phase']!=b['phase']
            if cross and (equal or group):
                overlaps.append(dict(a=a['id'],b=b['id'],phases=[a['phase'],b['phase']],exact=equal,groups=sorted(group)))
                for p in [a,b]:
                    if p['phase']=='train':blocked.add(p['id'])
            if equal and a['phase']==b['phase']=='train':withintrain_duplicates.append([a['id'],b['id']]);blocked.add(max(a['id'],b['id']))
            aspect_a=a['width']/a['height'];aspect_b=b['width']/b['height']
            distance=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
            if not equal and abs(aspect_a/aspect_b-1)<=.03 and distance<=4:
                near.append(dict(a=a['id'],b=b['id'],phases=[a['phase'],b['phase']],hamming=distance,action='quarantine_train' if cross and 'train' in [a['phase'],b['phase']] else 'diagnostic_only'))
                if cross:
                    for p in [a,b]:
                        if p['phase']=='train':blocked.add(p['id'])
    save('page-audit.json',dict(pages=pages,cross_split_overlaps=overlaps,near_candidates=near,train_pages_quarantined=sorted(blocked),within_train_exact_page_duplicates=withintrain_duplicates,
        limitations='pHash candidates can be shared templates, conservative quarantine is not human-confirmed duplication; existing handwritten writer IDs unavailable; pretraining contamination unknown'))
    docs={};lookup={};byimage={}
    for split in ['train','test']:
        path=REPO/f'data/raw/radu/fc_a/source/{split}.json';hashes[str(path)]=sha(path);d=read(path);docs[split]=d
        lookup[split]={x['file_name']:x for x in d['images']};byimage[split]=collections.defaultdict(list)
        for a in d['annotations']:byimage[split][a['image_id']].append(a)
    xmls=collections.defaultdict(list)
    for f in (REPO/'data/raw/radu/hdbpmn/native/data/words').rglob('*.xml'):xmls[f.stem].append(f)
    output=[];held=[];exclusions=[];native_counts=collections.Counter();empty_pages=[]
    for phase in ['train','validation']:
        for p in manifests[phase]:
            path=pathlib.Path(p['image'])
            with Image.open(path) as im:
                w,h=im.size
                if p['dataset']=='fc_a':
                    split=path.parent.name;info=lookup[split][path.name];assert (w,h)==(info['width'],info['height'])
                    records=fc_regions(byimage[split][info['id']],info['id']);annpath=REPO/f'data/raw/radu/fc_a/source/{split}.json'
                else:
                    annpath=unique_annotation(xmls[path.stem])
                    if annpath is None:
                        missing=dict(id=p['id'],phase=phase,domain=p['dataset'],reason='native_word_annotation_unavailable')
                        empty_pages.append(missing);exclusions.append(missing);continue
                    tree=ET.parse(annpath).getroot()
                    assert (w,h)==(int(tree.findtext('size/width')),int(tree.findtext('size/height')))
                    records=[]
                    for j,a in enumerate(tree.findall('object')):
                        b=a.find('bndbox');records.append(dict(region_id='gt-'+str(j),annotation_id=str(j),text=a.findtext('name'),bbox=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]))
                hashes[str(annpath)]=sha(annpath);eligible=0
                for r in records:
                    reasons=[];text=r['text'];box=r['bbox'];why=box_reason(box,w,h)
                    if not isinstance(text,str) or not norm(text):reasons.append('missing_or_empty_literal_transcription')
                    if why:reasons.append(why)
                    if why in ['invalid_or_tiny_box','nonfinite_box'] or not isinstance(text,str) or not norm(text):
                        exclusions.append(dict(page_id=p['id'],domain=p['dataset'],phase=phase,annotation=r,reasons=reasons));continue
                    box=[max(0,math.floor(box[0])),max(0,math.floor(box[1])),min(w,math.ceil(box[2])),min(h,math.ceil(box[3]))]
                    if min(box[2]-box[0],box[3]-box[1])<2:
                        exclusions.append(dict(page_id=p['id'],phase=phase,annotation=r,reasons=['no_visible_crop']));continue
                    if overlaps_neighbor(box,[o['bbox'] for o in records if o['region_id']!=r['region_id']]):reasons.append('neighbor_GT_overlap')
                    folder=ROOT/'public-crops'/phase/p['dataset'];folder.mkdir(parents=True,exist_ok=True)
                    crop=folder/(path.stem+'-'+r['region_id']+'.png');im.crop(box).save(crop)
                    row=dict(id=p['id']+'|'+r['region_id'],page_id=p['id'],region_id=r['region_id'],domain=p['dataset'],phase=phase,image=str(crop),
                        crop_sha256=sha(crop),source_image=str(path),source_sha256=p['image_sha256'],bbox=box,text=text,groups=p['groups'],
                        annotation_file=str(annpath),annotation_id=r['annotation_id'],scope_clean=not reasons,scope_risks=list(reasons),origin='publisher_native')
                    native_counts[phase+'|'+p['dataset']]+=1;eligible+=1
                    if phase=='train' and p['id'] in blocked:reasons.append('quarantined_page_similarity_or_leakage')
                    if phase=='train' and reasons:held.append(dict(row,hold_reasons=reasons))
                    else:output.append(row)
                if not eligible:empty_pages.append(dict(id=p['id'],phase=phase,domain=p['dataset']))
    trainold=read(REPO/'data/processed/ocr_v2/train-audit-round3/clean-train.json');valold=read(REPO/'data/experiments/ocr_model_only_20261112/validation-rows.json');testold=rows(OLD/'recognition_candidates.test.jsonl');oldmap={p['id']:p for p in oldpages}
    base=read(REPO/'data/experiments/ocr_multiline_comparison_20261112_01/cases.json')
    scope_map={(c['phase'],c['page_id'],c['region_id']):c for c in base if c['scope'] in ['validation','mixed']}
    for phase,rs in [('train',trainold),('validation',valold),('test',testold)]:
        for r in rs:
            path=OLD/r['image'];assert sha(path)==r['crop_sha256'];hashes[str(path)]=r['crop_sha256'];p=oldmap[r['page_id']]
            reasons=[]
            if phase=='train' and overlaps_neighbor(r.get('crop_bbox',r['bbox']),[o['bbox'] for o in p['regions'] if o['id']!=r['region_id'] and isinstance(o.get('text'),str) and norm(o['text'])]):reasons.append('neighbor_GT_overlap')
            if phase=='train' and r['page_id'] in blocked:reasons.append('quarantined_page_similarity_or_leakage')
            row=dict(id=r['page_id']+'|'+r['region_id'],page_id=r['page_id'],region_id=r['region_id'],domain='mixed',phase=phase,image=str(path),crop_sha256=r['crop_sha256'],
                source_image=p['image'],source_sha256=r['source_sha256'],bbox=r.get('crop_bbox',r['bbox']),text=r['text'],groups=[],annotation_file=str(OLD/'pages.jsonl'),annotation_id=r['region_id'],scope_clean=True,scope_risks=[],origin='existing_clean_train' if phase=='train' else 'existing_frozen_evaluation')
            if phase!='train':
                c=scope_map[phase,r['page_id'],r['region_id']];row['scope_clean']=c['scope_clean'];row['scope_risks']=c['scope_risks']
            if reasons:held.append(dict(row,hold_reasons=reasons))
            else:output.append(row)
    for c in base:
        if c['phase']!='test' or c['scope']!='gt':continue
        output.append(dict(id=c['page_id']+'|'+c['region_id'],page_id=c['page_id'],region_id=c['region_id'],domain=c['dataset'],phase='test',image=c['crop_path'],crop_sha256=c['crop_sha256'],source_image=c['source_image'],source_sha256=c['source_sha256'],bbox=c['bbox'],text=c['evaluation_reference'],groups=[],annotation_file='previous frozen native GT extraction',annotation_id=c['region_id'],scope_clean=c['scope_clean'],scope_risks=c['scope_risks'],origin='existing_frozen_public_test'))
    # Compare actual decoded crop pixels, irrespective of PNG encoding and source text.
    pixel_index={};crop_pixels={}
    for i,r in enumerate(output):
        with Image.open(r['image']) as im:
            rgb=im.convert('RGB');ph=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        r['pixel_sha256']=ph;crop_pixels.setdefault(ph,[]).append(r)
    drop={};duplicate_records=[]
    for ph,rs in crop_pixels.items():
        train=[r for r in rs if r['phase']=='train'];ev=[r for r in rs if r['phase']!='train']
        if train and ev:
            duplicate_records.append(dict(pixel_sha256=ph,train=[r['id'] for r in train],eval=[r['id'] for r in ev],reason='train_eval_exact_crop_pixels'))
            for r in train:drop[r['id']]='train_eval_exact_crop_pixels'
        elif len(train)>1:
            conflict=len({norm(r['text']) for r in train})>1
            duplicate_records.append(dict(pixel_sha256=ph,train=[r['id'] for r in train],reason='conflicting_exact_crop' if conflict else 'within_train_exact_crop'))
            for r in (train if conflict else sorted(train,key=lambda x:x['id'])[1:]):drop[r['id']]='conflicting_exact_crop' if conflict else 'within_train_exact_crop'
    final=[]
    for r in output:
        if r['id'] in drop:held.append(dict(r,hold_reasons=[drop[r['id']]]))
        else:final.append(r)
    save('crop-duplicates.json',duplicate_records);save('held-train.json',held);save('native-exclusions.json',exclusions);save('empty-native-pages.json',empty_pages)
    save('rows-before-length-audit.json',final);save('source-lock.json',hashes)
    result=dict(native_counts=dict(native_counts),final_counts=dict(collections.Counter(r['phase']+'|'+r['domain'] for r in final)),held_counts=dict(collections.Counter(reason for r in held for reason in r['hold_reasons'])),
        original_Radu_pages={s:len(rs) for s,rs in manifests.items()},existing_train_input=len(trainold),existing_validation=len(valold),existing_test=len(testold),
        cross_split_page_overlaps=len(overlaps),near_candidates=len(near),quarantined_train_pages=len(blocked),exact_crop_groups=len(duplicate_records),empty_native_pages=empty_pages,
        no_label_edits=True,no_structure_completion_used=True,no_neural_calls=True,seconds=time.perf_counter()-start)
    save('audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
