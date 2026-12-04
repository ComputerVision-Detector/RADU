"""Read-only native GT extension from fixed public validation pages."""
import argparse,hashlib,json,math,shutil,sys
import xml.etree.ElementTree as ET
from collections import defaultdict,Counter
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
PREVIOUS=ROOT.parent/'ocr_textline_refinement_20261112_01'
BASE=ROOT.parent/'ocr_multiline_comparison_20261112_01'
sys.path.insert(0,str(BASE))
from multiline import area,intersect,scope,normalize


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(name,v):(ROOT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def native_case(page,region,path,phase='validation'):
    others=[r for r in page['gt'] if r['region_id']!=region['region_id']]
    risks=['neighbor_GT_overlap:'+r['region_id'] for r in others if area(intersect(region['bbox'],r['bbox']))/max(1,area(r['bbox']))>=.1]
    return dict(id='public_validation_gt|'+page['id']+'|'+region['region_id'],phase=phase,dataset=page['dataset'],page_id=page['id'],
        region_id=region['region_id'],scope='validation',scope_kind='native_gt',unit=region['unit'],bbox=region['bbox'],coordinate_space='original',
        source_image=page['image'],source_sha256=page['source_sha256'],crop_path=str(path),crop_sha256=sha(path),
        original_reference=region['text'],evaluation_reference=region['text'],scope_risks=risks,scope_clean=not risks,word_targets=[])


def setup():
    if (ROOT/'source-lock.json').exists():raise FileExistsError('Already prepared')
    lock=read(PREVIOUS/'source-lock.json');assert all(sha(p)==s for p,s in lock['sha256'].items())
    assert all(sha(REPO/p)==s for p,s in lock['application'].items())
    for folder,names in [(PREVIOUS,['line_extract.py','test-detections.jsonl','validation-detections.jsonl','corpus-source.json',
                    'prediction-cache.json','test.predictions.jsonl','validation.predictions.jsonl','test-case-results.jsonl',
                    'validation-case-results.jsonl','infer.py','sentinels.json']),
                         (BASE,['multiline.py','baseline-provenance-verification.json'])]:
        for name in names:lock['sha256'][str(folder/name)]=sha(folder/name)
    corpus=read(PREVIOUS/'corpus-source.json')
    cache=read(PREVIOUS/'prediction-cache.json')
    for phase in ['validation','test']:
        for p in rows(PREVIOUS/(phase+'.predictions.jsonl')):
            if p['job_id'] in cache:assert cache[p['job_id']]['text']==p['text']
            cache[p['job_id']]=p
    save('prediction-cache.json',cache);save('baseline-cache.json',cache)
    shutil.copyfile(PREVIOUS/'infer.py',ROOT/'infer.py');shutil.copyfile(PREVIOUS/'sentinels.json',ROOT/'sentinels.json')
    manifest=REPO/'data/processed/radu/validation.jsonl';lock['sha256'][str(manifest)]=sha(manifest)
    allpages=rows(manifest);selected=[]
    for ds in ['fc_a','hdbpmn']:
        pool=[p for p in allpages if p['dataset']==ds]
        selected+=sorted(pool,key=lambda p:hashlib.sha256(('layout-val-v1|'+p['id']).encode()).hexdigest())[:16]
    test_pages={c['page_id'] for c in corpus if c['phase']=='test'}
    test_hashes={c['source_sha256'] for c in corpus if c['phase']=='test'}
    assert not ({p['id'] for p in selected}&test_pages)
    assert not ({p['image_sha256'] for p in selected}&test_hashes)
    rawpaths={s:REPO/f'data/raw/radu/fc_a/source/{s}.json' for s in ['train','test']}
    rawsets={s:read(p) for s,p in rawpaths.items()};anns=defaultdict(list)
    image_ids={(s,r['file_name']):r for s,raw in rawsets.items() for r in raw['images']}
    for s,raw in rawsets.items():
        for a in raw['annotations']:
            if a.get('category')=='text':anns[s,a['image_id']].append(a)
    for path in rawpaths.values():lock['sha256'][str(path)]=sha(path)
    xmls=defaultdict(list)
    for p in (REPO/'data/raw/radu/hdbpmn/native/data/words').rglob('*.xml'):xmls[p.stem].append(p)
    pages=[];exclusions=[];(ROOT/'validation-gt').mkdir()
    for index,p in enumerate(selected):
        image=Path(p['image']);assert sha(image)==p['image_sha256'];lock['sha256'][str(image)]=p['image_sha256']
        with Image.open(image) as im:
            w,h=im.size;native=[]
            if p['dataset']=='fc_a':
                split=image.parent.name;info=image_ids[split,image.name];assert (info['width'],info['height'])==(w,h)
                annpath=rawpaths[split]
                for a in anns[split,info['id']]:
                    x,y,bw,bh=a['bbox'];native.append((str(a['id']),a.get('text'),[x,y,x+bw,y+bh],'text_region'))
            else:
                assert len(xmls[image.stem])==1;annpath=xmls[image.stem][0];tree=ET.parse(annpath).getroot()
                assert (int(tree.findtext('size/width')),int(tree.findtext('size/height')))==(w,h)
                for j,a in enumerate(tree.findall('object')):
                    b=a.find('bndbox');native.append((str(j),a.findtext('name'),[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']],'word'))
            lock['sha256'][str(annpath)]=sha(annpath);gt=[]
            for aid,text,box,unit in native:
                box=[max(0,math.floor(box[0])),max(0,math.floor(box[1])),min(w,math.ceil(box[2])),min(h,math.ceil(box[3]))]
                if not isinstance(text,str) or not normalize(text) or not area(box):
                    exclusions.append(dict(page_id=p['id'],annotation_id=aid,text=text,bbox=box,reason='empty_text_or_invalid_box'));continue
                rid='gt-'+aid;path=ROOT/'validation-gt'/f'{index:02d}-{rid}.png';im.crop(box).save(path)
                gt.append(dict(region_id=rid,text=text,bbox=box,unit=unit,image=str(path)))
            page=dict(id=p['id'],dataset=p['dataset'],image=str(image),source_sha256=p['image_sha256'],width=w,height=h,gt=gt,annotation_file=str(annpath))
            pages.append(page)
            for r in gt:corpus.append(native_case(page,r,Path(r['image'])))
    save('public-validation-pages.json',pages);save('native-exclusions.json',exclusions)
    save('validation-page-selection.json',dict(manifest=str(manifest),selected=[p['id'] for p in selected],unused=[p['id'] for p in allpages if p['id'] not in {x['id'] for x in selected}],
        rule="first16 per dataset by sha256('layout-val-v1|'+id)",source_pages=len(allpages),selected_pages=len(selected),test_page_or_image_overlap=0))
    save('corpus-source.json',corpus);save('source-lock.json',lock)
    (ROOT/'validation-page-inputs.jsonl').write_text(''.join(json.dumps(dict(job_id=p['source_sha256'],image=p['image'],crop_sha256=p['source_sha256'],phase='validation'))+'\n' for p in pages))
    print('Prepared public validation',len(pages),'pages;',len(corpus)-9698,'native GT crops; labels copied without edits')


def append_detections():
    corpus=read(ROOT/'corpus-source.json');assert not any(c['id'].startswith('public_validation_det|') for c in corpus)
    pages={p['id']:p for p in read(ROOT/'public-validation-pages.json')}
    detections=read(ROOT/'validation-page-detections.json')
    for result in detections:
        page=pages[result['page_id']];gts=page['gt']
        for region in result['regions']:
            box=region['bbox'];kind=scope(box,gts)
            inside=[g for g in gts if area(intersect(box,g['bbox']))/max(1,area(g['bbox']))>=.1]
            ref=inside[0]['text'] if kind=='complete_single_gt' else None
            targets=[g['text'] for g in gts if area(intersect(box,g['bbox']))/max(1,area(g['bbox']))>=.95] if page['dataset']=='hdbpmn' else []
            corpus.append(dict(id='public_validation_det|'+page['id']+'|'+region['region_id'],phase='validation',dataset=page['dataset'],page_id=page['id'],
                 region_id=region['region_id'],scope='det',scope_kind=kind,unit='detected_line',bbox=box,coordinate_space='original',source_image=page['image'],
                 source_sha256=page['source_sha256'],crop_path=region['image'],crop_sha256=region['crop_sha256'],original_reference=None,evaluation_reference=ref,
                 scope_risks=[],scope_clean=True,word_targets=targets))
    save('corpus-source.json',corpus)
    for phase in ['validation','test']:
        jobs={c['crop_sha256']:dict(job_id=c['crop_sha256'],image=c['crop_path'],crop_sha256=c['crop_sha256'],phase=phase) for c in corpus if c['phase']==phase}
        (ROOT/(phase+'-detector-inputs.jsonl')).write_text(''.join(json.dumps(j)+'\n' for j in jobs.values()))
    save('corpus-summary.json',dict(cases=len(corpus),counts=dict(Counter(c['phase']+'|'+c['dataset']+'|'+c['scope'] for c in corpus))))
    print('Frozen corpus source',len(corpus),'cases',read(ROOT/'corpus-summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','append']);a=p.parse_args();setup() if a.action=='setup' else append_detections()
