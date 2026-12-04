"""CPU-only audit of saved OCR outputs. Writes exclusively below this experiment."""
import csv
import hashlib
import io
import json
import math
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from diagnostic import (area, best_match, intersection, metrics, normalize,
                        scripts, select_queue, transform_box, union_area)

ROOT = Path(__file__).resolve().parent
REPO = Path('/home/user/Desktop/RADU')
PUBLIC = REPO/'data/experiments/radu_test_lora_20261112_01'
INTEGRATION = REPO/'data/experiments/radu_lora_backend_integration_20261112_01'
DATA = REPO/'data/processed/ocr_v2/pilot-v2'
CATEGORIES = {
    'A': 'GT 범위·공통 불일치', 'B': 'crop 경계 신호', 'C': 'LoRA 퇴행·누락',
    'D': '식별자·문자권 변화', 'E': '표기·직렬화 차이', 'F': '미검출 의심',
    'G': '분할·병합·순서 의심', 'H': 'GT 미연결 검출', 'I': '지표 개선 후 잔여 오류',
}
START = time.perf_counter()
HASHES = {}
cv2.setNumThreads(2)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(name, value):
    (ROOT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def bind(path, expected=None):
    path = str(Path(path).resolve()); actual = digest(path)
    if expected and actual != expected:
        raise ValueError('Frozen input drift: '+path)
    if path in HASHES and HASHES[path] != actual:
        raise ValueError('Input changed during audit: '+path)
    HASHES[path] = actual
    return actual


def flag(case, category, reason, priority=1):
    case['flags'].setdefault(category, []).append(reason)
    case['priority_by_type'][category] = max(priority, case['priority_by_type'].get(category, 0))


def boundary(path):
    """Foreground connected component reaching edge; also catches diagram rules, not proof of text cut."""
    with Image.open(path) as image:
        a = np.array(image.convert('L'))
    threshold, bw = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    border = np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    foreground = (bw == 0 if np.median(border) > threshold else bw != 0).astype('uint8')
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(foreground, 8)
    h, w = a.shape; sides = set(); substantial = 0
    for x, y, cw, ch, pixels in stats[1:]:
        if pixels < max(8, a.size*.0005) or max(cw,ch) < 4:
            continue
        touched=[]
        if x <= 0:touched.append('left')
        if y <= 0:touched.append('top')
        if x+cw >= w:touched.append('right')
        if y+ch >= h:touched.append('bottom')
        if touched:
            sides.update(touched); substantial += int(pixels)
    return {'sides': sorted(sides), 'component_pixels':substantial, 'size':[w,h]}


def text_flags(case):
    ref, base, lora = case['reference'], case['base'], case['lora']
    bm, lm = metrics(ref, base), metrics(ref, lora)
    case['base_metrics'], case['lora_metrics'] = bm, lm
    if bm is None or lm is None:
        return
    a, b, c = normalize(ref), normalize(base), normalize(lora)
    if b == c and b != a and lm['errors'] >= max(2, .2*len(a)) and b.casefold()!=a.casefold():
        flag(case,'A','두 모델의 동일 출력이 GT와 다름: GT/필체/공통 모델 오류를 원본으로 구분',lm['errors'])
    delta = lm['errors']-bm['errors']
    if delta > 0 and (bm['exact'] or delta >= 2):
        semantic_mismatch=re.sub(r'\s+','',c).casefold()!=re.sub(r'\s+','',a).casefold()
        flag(case,'C',f'같은 crop에서 LoRA 문자 오류 {bm["errors"]} → {lm["errors"]}',delta+int(bm['exact'])*8+int(semantic_mismatch)*100)
    if lm['deletions']-bm['deletions'] >= 2 or (a and not c):
        flag(case,'C','LoRA 삭제 오류 증가 또는 빈 출력 (편집 경로에 따른 S/D/I 구분은 보조 신호)',max(1,delta))
    new_scripts = scripts(lora)-scripts(ref)
    if new_scripts:
        flag(case,'D','GT에 없는 문자권: '+', '.join(sorted(new_scripts)),12+lm['errors'])
    identifier = bool(re.search(r'[A-Za-z]+_[A-Za-z0-9_]+|[A-Za-z]+\d|\[[^\]]*\d', ref))
    if identifier and lm['errors']:
        flag(case,'D','식별자·숫자·차원 표기 불일치',2+max(0,delta))
    compact = lambda s: re.sub(r'\s+','',s).casefold()
    if c != a and compact(c) == compact(a):
        flag(case,'E','공백·대소문자를 제거하면 일치 (원본 GT와 정식 CER는 그대로 유지)',lm['errors'])
    if any(token in base or token in lora for token in ('\\frac','\\text','\\mathrm','\\(','\\[','$$')):
        flag(case,'E','TeX/직렬화 표기 포함: 실제 의미 오류와 별도로 원본 확인',abs(delta)+1)
    improvement = bm['errors']-lm['errors']
    if improvement >= max(5, .25*len(a)) and lm['errors'] > 0:
        flag(case,'I',f'CER 오류 수는 {bm["errors"]} → {lm["errors"]}로 감소했지만 정답 문자열 불일치',improvement)


def case_from(row, page, scope, base, lora, stage):
    return dict(id=scope+'|'+row['page_id']+'|'+row['region_id'], dataset=row['dataset'],
        page_id=row['page_id'], region_id=row['region_id'], scope=scope, stage=stage,
        unit=row.get('unit','text_line'), coordinate_space='original',
        source_image=page['image'], source_sha256=page['source_sha256'],
        original_bbox=row['bbox'], bbox=row.get('crop_bbox',row['bbox']), crop_path=str(row['image']),
        crop_sha256=row['crop_sha256'], reference=row.get('text'), gt_items=[],
        base=base,lora=lora,flags={},priority_by_type={},human_status='pending',
        limitations=[], order=row.get('order'), direction=row.get('direction','unknown'))


def write_csv(name, cases):
    fields=['id','dataset','page_id','region_id','scope','stage','unit','review_type','tier',
            'flags','reasons','reference','gt_items','base','lora','base_errors','lora_errors',
            'reference_chars','bbox','crop_sha256','source_sha256','human_status','limitations']
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as handle:
        out=csv.DictWriter(handle,fields);out.writeheader()
        for c in cases:
            row={k:c.get(k) for k in fields}
            row['reasons']=c['flags'];row['flags']=list(c['flags'])
            for arm in ['base','lora']:
                m=c.get(arm+'_metrics');row[arm+'_errors']=None if m is None else m['errors']
            row['reference_chars']=(c.get('lora_metrics') or {}).get('reference_chars')
            for k,v in row.items():
                if isinstance(v,(dict,list)):row[k]=json.dumps(v,ensure_ascii=False)
            out.writerow(row)


def build():
    save('PROTOCOL.json',{
        'purpose':'저장된 출력의 읽기 전용 진단',
        'new_model_calls':0,'optimizer_steps':0,'original_gt_edits':0,
        'normalization':'NFC; collapse whitespace; strip; preserve punctuation and case; display raw GT/output',
        'categories':CATEGORIES,'queue_max_per_type':6,'first_pass_per_type':2,
        'selection':'deterministic; one primary type per unique crop; dataset/page diversity; known two diagnostic anchors allowed',
        'thresholds':{'GT_to_det_coverage':.5,'neighbor_crop_overlap_of_neighbor':.1,
          'LoRA_regression':'base exact and worse, or error delta >=2; deletion delta>=2',
          'common_disagreement':'same outputs, errors>=max(2,0.2*reference_chars), not case-only',
          'residual_after_improvement':'improvement>=max(5,0.25*reference_chars), remaining errors>0',
          'boundary':'Otsu polarity from border median; connected component >=max(8,0.0005*pixels), span>=4 touches outer edge'},
        'interpretation':['flags are questions, not adjudications','GT absent is N/A, never an empty transcription',
          'do not pool word, region and line denominators','GT crop predictions are not missed-detection outputs',
          'public raw page path differs from RADU preprocessing','app two-page comparison mixes crop and preprocessing',
          'word-to-line merge can be valid; spatial order is a diagnostic, not certified reading GT',
          'exploratory reused tests, not independent writer/generalization evidence'],
        'human_decisions':'separate review notes only; no GT replacement field or model update',
        'anchors':{'mixed|hf-0013|hf-0013-line-0019':'A','mixed|hf-0008|hf-0008-line-0010':'D'},
    })
    print('Bind frozen sources and saved predictions',flush=True)
    old=read(PUBLIC/'input-lock.json')['hashes']
    for path,sha in old.items():
        if any(t in path for t in ['/data/raw/','/data/processed/','/models/','/best-adapter/']):bind(path,sha)
    selected=REPO/'data/experiments/ocr_v2_vl_lora/train/best-adapter/adapter_model.safetensors'
    assert HASHES[str(selected)]=='ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5'
    for folder,names in [(PUBLIC,['input-lock.json','generation-lock.json','pages.json','gt-rows.json','det-rows.json',
                                'base.predictions.jsonl','lora.predictions.jsonl','metrics.json']),
                         (INTEGRATION,['recognition-cases.json','recognition-validation.json','recognition-input-lock.json',
                           'pipeline-diagnostics.json','smoke-input-lock.json','smoke-03.json','smoke-04.json']),
                         (DATA,['pages.jsonl','recognition_candidates.test.jsonl'])]:
        for name in names:bind(folder/name)
    assert HASHES[str(DATA/'recognition_candidates.test.jsonl')]==read(INTEGRATION/'recognition-input-lock.json')['test_rows_file_sha256']
    pages={p['id']:p for p in read(PUBLIC/'pages.json')}
    gt=read(PUBLIC/'gt-rows.json');dets=read(PUBLIC/'det-rows.json')
    predictions={arm:{(p['scope'],p['page_id'],p['region_id']):p for p in rows(PUBLIC/(arm+'.predictions.jsonl'))}
                 for arm in ['base','lora']}
    assert all(not p.get('error') and not p.get('hit_generation_limit') for arm in predictions.values() for p in arm.values())
    assert all(len(v)==9109 for v in predictions.values())
    # Verify OCR strings against publisher GT, rather than treating derived evaluation JSON as a new GT.
    raw_coco={s:read(REPO/f'data/raw/radu/fc_a/source/{s}.json') for s in ['train','test']}
    fc_anns={s:{str(a['id']):a for a in raw['annotations']} for s,raw in raw_coco.items()}
    native_by_page={}
    for pid,p in pages.items():
        bind(p['image'],p['source_sha256'])
        if p['dataset']=='hdbpmn':
            native_by_page[pid]=ET.parse(p['annotation_file']).getroot().findall('object')
    for row in gt:
        p=pages[row['page_id']];idx=row['region_id'][3:]
        if row['dataset']=='fc_a':
            original=fc_anns[Path(p['image']).parent.name][idx]['text']
        else:original=native_by_page[row['page_id']][int(idx)].findtext('name')
        assert original==row['text'],('GT text mismatch',row)
    mixed_rows=rows(DATA/'recognition_candidates.test.jsonl')
    mixed_ids={r['page_id'] for r in mixed_rows}
    mixed_pages={p['id']:p for p in rows(DATA/'pages.jsonl') if p['id'] in mixed_ids}
    assert len(mixed_pages)==17
    for p in mixed_pages.values():bind(p['image'],p['source_sha256'])
    pairs={(c['page_id'],c['region_id']):c for c in read(INTEGRATION/'recognition-cases.json')}
    cases=[];by_page=defaultdict(list);by_id={}
    print('Analyze saved GT crops and boundary signals',flush=True)
    for n,row in enumerate(gt+mixed_rows):
        mixed=n>=len(gt)
        if mixed:
            row=dict(row,dataset='mixed',unit='text_line',image=str(DATA/row['image']))
            page=mixed_pages[row['page_id']];pair=pairs[row['page_id'],row['region_id']]
            rawregion=next(x for x in page['regions'] if x['id']==row['region_id'])
            assert rawregion['text']==row['text']==pair['reference']
            base,lora=pair['base'],pair['lora'];scope='mixed'
        else:
            page=pages[row['page_id']];scope='gt'
            base,lora=[predictions[a]['gt',row['page_id'],row['region_id']]['text'] for a in ['base','lora']]
        bind(row['image'],row['crop_sha256'])
        c=case_from(row,page,scope,base,lora,'GT crop · 동일 입력 인식 비교')
        c['gt_items']=[{'region_id':row['region_id'],'text':row['text'],'bbox':row['bbox'],'eligible':True}]
        text_flags(c);c['boundary']=boundary(row['image'])
        if c['boundary']['sides']:
            flag(c,'B','전경 연결 성분이 crop 가장자리에 닿음: '+', '.join(c['boundary']['sides'])+' (글자/도형 선 여부 수동 확인)',len(c['boundary']['sides'])+10*int(c['lora_metrics']['errors']>0))
        if mixed:
            for neighbor in page['regions']:
                if neighbor['id']==row['region_id'] or not area(neighbor['bbox']):continue
                fraction=area(intersection(row['crop_bbox'],neighbor['bbox']))/area(neighbor['bbox'])
                if fraction>=.1:
                    flag(c,'A',f'crop이 이웃 GT {neighbor["id"]} 영역의 {fraction:.1%}와 겹침 (실제 잉크 확인 필요)',fraction*100)
        if c['id']=='mixed|hf-0013|hf-0013-line-0019':c['anchor']='A'
        if c['id']=='mixed|hf-0008|hf-0008-line-0010':c['anchor']='D'
        cases.append(c);by_page[row['page_id']].append(c);by_id[c['id']]=c
        if (n+1)%1000==0:print('GT crops',n+1,flush=True)
    all_pages=dict(pages,**mixed_pages)
    crop_pixel_checks=[]
    for pid,native_cases in by_page.items():
        with Image.open(all_pages[pid]['image']) as source:
            source=ImageOps.exif_transpose(source).convert('RGB')
            for c in native_cases:
                with Image.open(c['crop_path']) as crop:
                    expected=np.array(source.crop(c['bbox']))
                    actual=np.array(crop.convert('RGB'))
                same=expected.shape==actual.shape and np.array_equal(expected,actual)
                crop_pixel_checks.append({'id':c['id'],'exact_source_crop_pixels':same})
                if not same:flag(c,'B','저장 GT crop과 원본 bbox crop 픽셀 불일치: 좌표/변환/전처리 경로 검토 필요',100)
    save('crop-pixel-checks.json',crop_pixel_checks)
    # Public detections use their original saved pixels/outputs. No detection is rerun.
    det_by_page=defaultdict(list)
    for row in dets:
        bind(row['image'],row['crop_sha256']);page=pages[row['page_id']]
        base,lora=[predictions[a]['det',row['page_id'],row['region_id']]['text'] for a in ['base','lora']]
        c=case_from(dict(row,text=None),page,'det',base,lora,'원본 페이지 검출 crop · 저장 출력')
        c['base_metrics']=None;c['lora_metrics']=None;c['boundary']=boundary(row['image'])
        cases.append(c);det_by_page[c['page_id']].append(c);by_id[c['id']]=c
    # Reconstruct the two app inputs and all 57 actual crops, with byte-hash checks before use.
    print('Reconstruct two saved RADU preprocessing inputs on CPU only',flush=True)
    sys.path.insert(0,str(REPO))
    from src.cv.preprocess import preprocess_image
    pipelines={p['id']:p for p in read(INTEGRATION/'pipeline-diagnostics.json')}
    reconstruct=[];processed_pages={}
    (ROOT/'reconstructed').mkdir(exist_ok=True)
    for num,pid in [(3,'hf-0008'),(4,'hf-0013')]:
        doc=read(INTEGRATION/f'smoke-{num:02}.json');page=mixed_pages[pid]
        with Image.open(page['image']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))[:,:,::-1]
        result=preprocess_image(a);image=Image.fromarray(result[:,:,::-1]);target=ROOT/'reconstructed'/f'{pid}-input.png'
        image.save(target);actual=digest(target);expected=doc['ocr']['metadata']['input_sha256']
        assert actual==expected,('App input reconstruction mismatch',pid,actual,expected)
        processed_pages[pid]=str(target)
        count=0
        for line in doc['ocr']['lines']:
            path=ROOT/'reconstructed'/f'{pid}-{line["id"]}.png';image.crop(line['bbox']).save(path)
            assert digest(path)==line['crop_sha256'],('App crop reconstruction mismatch',pid,line['id'])
            row=dict(page_id=pid,dataset='mixed',region_id=line['id'],bbox=line['bbox'],image=str(path),
                     crop_sha256=line['crop_sha256'],text=None,unit='detected_line')
            c=case_from(row,page,'appdet',None,line['text'],'RADU 전처리 후 검출 crop · 저장 LoRA 출력')
            c['coordinate_space']='processed';c['processed_image']=str(target);c['original_bbox']=None
            c['base_metrics']=None;c['lora_metrics']=None
            c['limitations'].append('동일 검출 crop의 base 출력 없음: base=N/A; GT crop 비교에는 전처리 차이도 포함')
            c['boundary']=boundary(path);cases.append(c);det_by_page[pid].append(c);by_id[c['id']]=c;count+=1
        reconstruct.append(dict(page_id=pid,input_sha256=actual,input_matches=True,crops=count,all_crop_hashes_match=True,
                                geometric_transforms=pipelines[pid]['geometric_transforms']))
    save('reconstruction.json',reconstruct)
    print('Associate detections without making absent labels into negative GT',flush=True)
    coverage=[];common_pairs=[];scope_page=[]
    for pid,gts in by_page.items():
        page=all_pages[pid]
        if pid not in det_by_page:
            coverage.append(dict(page_id=pid,dataset='mixed',detector_evaluated=False,eligible_gt=len(gts),
                                 covered_gt=None,missing_gt=None,unmatched_detections=None))
            continue
        detections=det_by_page[pid];transforms=pipelines[pid]['geometric_transforms'] if pid in mixed_pages else []
        assigned=defaultdict(list);missing=[]
        all_native=page['regions'] if pid in mixed_pages else [{'id':x['region_id'],'text':x['reference'],'bbox':x['bbox'],'hold_reasons':[]} for x in gts]
        for c in gts:
            mapped=transform_box(c['original_bbox'],transforms) if transforms else c['original_bbox']
            di=best_match(mapped,detections)
            c['detector_association']={'mapped_bbox':mapped,'detector_id':None if di is None else detections[di]['id']}
            if di is None:
                missing.append(c['id']);partials=[intersection(mapped,d['bbox']) for d in detections if area(intersection(mapped,d['bbox']))]
                fraction=union_area(partials)/max(1,area(mapped))
                flag(c,'F',f'어느 단일 검출도 GT 면적의 50%를 덮지 못함; 검출 합집합 면적 비율 {fraction:.1%}',10+len(c['reference']))
                c['limitations'].append('표시된 인식 결과는 GT crop 추론이며, 실제 미검출 경로의 OCR 출력이 아님')
                if fraction>=.5 and len(partials)>1:
                    flag(c,'G','GT가 여러 부분 검출에 걸쳐 나뉨: 합집합은 50% 이상, 단일 검출은 미달',12)
            else:assigned[di].append(c)
        for i,c in enumerate(detections):
            attached=assigned[i]
            c['gt_items']=[{'region_id':g['region_id'],'text':g['reference'],
                           'bbox':g['bbox'],'mapped_bbox':g['detector_association']['mapped_bbox'],'eligible':True} for g in attached]
            # Outside/held GT is context only and is never silently added to the CER denominator.
            held=[]
            eligible_ids={g['region_id'] for g in gts}
            for native in all_native:
                box=transform_box(native['bbox'],transforms) if transforms else native['bbox']
                if native['id'] not in eligible_ids and area(intersection(box,c['bbox']))/max(1,area(box))>=.5:
                    held.append(dict(region_id=native['id'],text=native['text'],bbox=native['bbox'],mapped_bbox=box,
                                     eligible=False,hold_reasons=native.get('hold_reasons',[])))
            c['held_context_gt']=held
            if not attached:
                reason='선별된 유효 GT와 미연결: GT 범위 밖 텍스트·기호·도형·오탐 여부 미확정; CER=N/A'
                if held:reason+='; 제외/보류된 GT와는 연결됨'
                flag(c,'H',reason,4+min(30,len(c['lora'] or '')))
            elif len(attached)==1:
                c['reference']=attached[0]['reference'];text_flags(c)
                g=attached[0];gm=g['lora_metrics'];dm=metrics(c['reference'],c['lora'])
                common_pairs.append(dict(dataset=c['dataset'],page_id=pid,gt_id=g['id'],det_id=c['id'],
                   reference_chars=gm['reference_chars'],gt_lora_errors=gm['errors'],det_lora_errors=dm['errors'],
                   gt_base_errors=g['base_metrics']['errors'],det_base_errors=(metrics(c['reference'],c['base']) or {}).get('errors'),
                   comparison='raw page: input crop changes' if c['scope']=='det' else 'RADU app: crop + preprocessing changes'))
            else:
                c['limitations'].append('여러 GT 항목이 하나의 검출로 연결됨: 원문 항목을 나열하며 임의 결합 CER는 계산하지 않음')
                bxs=[g['detector_association']['mapped_bbox'] for g in attached]
                heights=sorted(b[3]-b[1] for b in bxs);mid=heights[len(heights)//2]
                centers=[(b[1]+b[3])/2 for b in bxs]
                multiline=max(centers)-min(centers)>.65*mid
                by_y=sorted(attached,key=lambda g:(g['detector_association']['mapped_bbox'][1],g['detector_association']['mapped_bbox'][0]))
                by_x=sorted(attached,key=lambda g:g['detector_association']['mapped_bbox'][0])
                differs=[g['id'] for g in by_y]!=[g['id'] for g in by_x]
                if multiline or differs:
                    flag(c,'G',f'{len(attached)}개 GT가 한 crop에 연결; 여러 행/기하 정렬 차이 신호 (단어→한 행 병합 자체는 오류 아님)',len(attached)+int(multiline)*8)
            if c['boundary']['sides'] and (not attached or len(attached)>1):
                flag(c,'B','검출 crop 경계에 전경 성분이 닿음 (도형 선 포함 가능)',len(c['boundary']['sides']))
        coverage.append(dict(page_id=pid,dataset=gts[0]['dataset'],detector_evaluated=True,eligible_gt=len(gts),
             detections=len(detections),covered_gt=len(gts)-len(missing),missing_gt=len(missing),
             unmatched_detections=sum(not assigned[i] for i in range(len(detections))),
             merged_detections=sum(len(v)>1 for v in assigned.values()),missing_ids=missing))
        if pid in mixed_pages:
            # Pair inversions relative to available annotation order are warnings, not corrected order.
            sequence=[(g['order'],i,g['id']) for i in sorted(assigned) for g in assigned[i] if g.get('order') is not None]
            inversions=[(a,b) for k,a in enumerate(sequence) for b in sequence[k+1:] if a[0]>b[0] and a[1]!=b[1]]
            for a,b in inversions:
                for index in [a[1],b[1]]:flag(detections[index],'G','저장된 y,x 검출 순서와 기존 GT order의 역전이 있음 (읽기 순서 정답 재검수 전 확정 아님)',15)
            # Hold OCR strings and eligible subset fixed; vary only serialization order.
            singles=[(i,assigned[i][0]) for i in sorted(assigned) if len(assigned[i])==1 and assigned[i][0].get('order') is not None]
            in_gt_order=sorted(singles,key=lambda t:t[1]['order'])
            reference=' '.join(g['reference'] for i,g in in_gt_order)
            aligned=' '.join(detections[i]['lora'] for i,g in in_gt_order)
            detected=' '.join(detections[i]['lora'] for i,g in singles)
            scope_page.append(dict(page_id=pid,gt_order_pair_inversions=len(inversions),eligible_gt=len(gts),
                 one_to_one_subset=len(singles),reference=reference,
                 lora_serialized_in_stored_gt_order=aligned,lora_serialized_in_detector_order=detected,
                 stored_gt_order_metrics=metrics(reference,aligned),detector_order_metrics=metrics(reference,detected),
                 unchanged_ocr_strings=True,
                 warning='Two saved app pages; fixed common one-to-one subset only; uses recorded GT order, not human-confirmed reading truth or full-page CER'))
    # GT-free FC pages: detector positives have no negative adjudication.
    for pid,page in pages.items():
        if pid in by_page:continue
        detections=det_by_page[pid]
        for c in detections:flag(c,'H','페이지에 OCR GT가 없음: no_text로 검수된 음성 GT가 아니므로 오탐 판정 불가; CER=N/A',4+min(30,len(c['lora'] or '')))
        coverage.append(dict(page_id=pid,dataset=page['dataset'],detector_evaluated=True,eligible_gt=0,
                             detections=len(detections),covered_gt=0,missing_gt=0,unmatched_detections=len(detections),merged_detections=0))
    aggregates={}
    for ds in ['fc_a','hdbpmn','mixed']:
        native=[c for c in cases if c['dataset']==ds and c['scope'] in ['gt','mixed']]
        agg={'samples':len(native),'pages':len({c['page_id'] for c in native}),
             'unit':'word' if ds=='hdbpmn' else 'text_region' if ds=='fc_a' else 'text_line'}
        for arm in ['base','lora']:
            ms=[c[arm+'_metrics'] for c in native];den=sum(m['reference_chars'] for m in ms)
            agg[arm]=dict(errors=sum(m['errors'] for m in ms),reference_chars=den,
                         cer=sum(m['errors'] for m in ms)/den,exact=sum(m['exact'] for m in ms))
        agg.update(improved=sum(c['lora_metrics']['errors']<c['base_metrics']['errors'] for c in native),
                   regressed=sum(c['lora_metrics']['errors']>c['base_metrics']['errors'] for c in native),
                   same_error_count=sum(c['lora_metrics']['errors']==c['base_metrics']['errors'] for c in native),
                   exact_gained=sum(not c['base_metrics']['exact'] and c['lora_metrics']['exact'] for c in native),
                   exact_lost=sum(c['base_metrics']['exact'] and not c['lora_metrics']['exact'] for c in native),
                   lora_remaining_error=sum(not c['lora_metrics']['exact'] for c in native),
                   lora_spacing_case_only=sum(not c['lora_metrics']['exact'] and re.sub(r'\s+','',normalize(c['reference'])).casefold()==re.sub(r'\s+','',normalize(c['lora'])).casefold() for c in native))
        aggregates[ds]=agg
    expected=read(PUBLIC/'metrics.json')['metrics']['gt']
    for ds in ['fc_a','hdbpmn']:
        for arm in ['base','lora']:
            assert aggregates[ds][arm]['errors']==expected[ds][arm]['errors']
            assert aggregates[ds][arm]['reference_chars']==expected[ds][arm]['reference_units']
    assert (aggregates['mixed']['base']['errors'],aggregates['mixed']['lora']['errors'],aggregates['mixed']['lora']['reference_chars'])==(940,675,4401)
    impacts={}
    for ds in ['fc_a','hdbpmn','mixed']:
        sub=[c for c in common_pairs if c['dataset']==ds];den=sum(c['reference_chars'] for c in sub)
        impacts[ds]={'matched_single_GT_cases':len(sub),'reference_chars':den,
            'gt_crop_lora_CER':sum(c['gt_lora_errors'] for c in sub)/den if den else None,
            'det_crop_lora_CER':sum(c['det_lora_errors'] for c in sub)/den if den else None,
            'det_crop_worse':sum(c['det_lora_errors']>c['gt_lora_errors'] for c in sub),
            'det_crop_better':sum(c['det_lora_errors']<c['gt_lora_errors'] for c in sub),
            'same_error_count':sum(c['det_lora_errors']==c['gt_lora_errors'] for c in sub),
            'scope':'same GT subset; misses, multi-GT crops and unmatched excluded; app includes preprocessing difference'}
    queue=select_queue(cases,list(CATEGORIES),limit=6)
    print('Select human questions',len(queue),flush=True)
    for k,c in enumerate(queue,1):
        c['review_id']=f'R{k:03d}';c['category_label']=CATEGORIES[c['review_type']]
        prepare_assets(c,all_pages,processed_pages)
    flags={cat:{'label':label,'flagged_cases':sum(cat in c['flags'] for c in cases),
                           'selected':sum(c['review_type']==cat for c in queue),
                           'first_pass':sum(c['review_type']==cat and c['tier']==1 for c in queue)} for cat,label in CATEGORIES.items()}
    summary=dict(gt_cases=sum(c['scope'] in ['gt','mixed'] for c in cases),
       detector_cases=sum(c['scope'] in ['det','appdet'] for c in cases),source_pages=len(all_pages),
       detection_evaluated_pages=len(det_by_page),new_model_calls=0,optimizer_steps=0,gt_edits=0,
       aggregates=aggregates,crop_impact_common_subset=impacts,categories=flags,
       flagged_unique_cases=sum(bool(c['flags']) for c in cases),review_cases=len(queue),
       first_pass_cases=sum(c['tier']==1 for c in queue),selected_source_pages=len({c['page_id'] for c in queue}),
       coverage_by_dataset={ds:{key:sum(c.get(key) or 0 for c in coverage if c['dataset']==ds and c['detector_evaluated'])
          for key in ['eligible_gt','detections','covered_gt','missing_gt','unmatched_detections','merged_detections']} for ds in ['fc_a','hdbpmn','mixed']},
       mixed_pages_without_detection=15,reading_order=scope_page,
       crop_pixel_checks={'checked':len(crop_pixel_checks),'exact':sum(x['exact_source_crop_pixels'] for x in crop_pixel_checks),
                          'mismatch':sum(not x['exact_source_crop_pixels'] for x in crop_pixel_checks)},
       caveats=['nonexclusive heuristic counts; no human confirmed GT/FP yet','different native units never pooled into one CER',
          'only existing exploratory test subsets; no independent test or writer claim','no new LoRA, GT, or application change',
          'single-GT association is geometric, not proof of equal semantic crop scope'],
       seconds_before_final_verification=round(time.perf_counter()-START,2))
    save('summary.json',summary);save('coverage.json',coverage);save('common-crop-pairs.json',common_pairs)
    save('review-queue.json',queue)
    with (ROOT/'all-diagnostics.jsonl').open('w') as handle:
        for c in cases:handle.write(json.dumps(c,ensure_ascii=False)+'\n')
    write_csv('all-diagnostics.csv',cases);write_csv('review-queue.csv',queue)
    save('input-lock.json',{'sha256':HASHES,'adapter_sha256':HASHES[str(selected)],'new_model_calls':0,
         'normalization_only_for_scoring':True,'source_app_hashes':'application-before.json'})
    payload=json.dumps({'summary':summary,'categories':CATEGORIES,'queue':queue},ensure_ascii=False).replace('<','\\u003c')
    template=(ROOT/'review_template.html').read_text()
    (ROOT/'review.html').write_text(template.replace('__PAYLOAD__',payload))
    # Verify all sources, weights and current application against their before snapshots.
    print('Verify source, model, GT and application preservation',flush=True)
    drift=[path for path,sha in HASHES.items() if digest(path)!=sha]
    app_before=read(ROOT/'application-before.json')
    app_drift=[name for name,sha in app_before.items() if digest(REPO/name)!=sha]
    verification={'bound_source_files':len(HASHES),'source_hash_drift':drift,
       'application_files_checked':len(app_before),'application_hash_drift':app_drift,
       'adapter_unchanged':digest(selected)==HASHES[str(selected)],'new_model_calls':0,'optimizer_steps':0,
       'gt_edits':0,'reconstructed_app_pages':len(reconstruct),'verified_app_crops':sum(x['crops'] for x in reconstruct),
       'queue_unique':len({x['id'] for x in queue})==len(queue),
       'queue_per_type_limit':all(v['selected']<=6 for v in flags.values()),
       'asset_paths_valid':all((ROOT/v).is_file() for c in queue for v in c['assets'].values()),
       'wall_seconds':round(time.perf_counter()-START,2),'model_modules_imported':[x for x in ['torch','paddle','transformers','peft'] if x in sys.modules]}
    save('verification.json',verification)
    assert not drift and not app_drift and not verification['model_modules_imported'],verification
    print(json.dumps({'summary':summary,'verification':verification},ensure_ascii=False),flush=True)


def asset_copy(path, expected):
    path=Path(path);name='assets/'+expected[:20]+path.suffix.lower()
    target=ROOT/name;target.parent.mkdir(exist_ok=True)
    if not target.exists():shutil.copyfile(path,target)
    assert digest(target)==expected
    return name


def prepare_assets(c,pages,processed):
    page=pages[c['page_id']];original=asset_copy(c['source_image'],c['source_sha256'])
    crop=asset_copy(c['crop_path'],c['crop_sha256'])
    context_source=c.get('processed_image',c['source_image'])
    with Image.open(context_source) as image:
        image=ImageOps.exif_transpose(image).convert('RGB')
        box=c['bbox'];w,h=image.size
        padding=max(28,(box[3]-box[1])*.9)
        region=[max(0,int(box[0]-padding)),max(0,int(box[1]-padding)),
                min(w,int(box[2]+padding)),min(h,int(box[3]+padding))]
        context=image.crop(region);draw=ImageDraw.Draw(context)
        transforms=[]
        if c['coordinate_space']=='processed':
            record=next(x for x in read(ROOT/'reconstruction.json') if x['page_id']==c['page_id'])
            transforms=record['geometric_transforms']
        native=page.get('regions',page.get('gt',[]))
        for gt in native:
            gbox=transform_box(gt['bbox'],transforms) if transforms else gt['bbox']
            if not area(intersection(gbox,region)):continue
            selected=gt.get('id',gt.get('region_id')) in {x['region_id'] for x in c['gt_items']}
            draw.rectangle([gbox[0]-region[0],gbox[1]-region[1],gbox[2]-region[0],gbox[3]-region[1]],
                           outline='#ed3757' if selected else '#a07120',width=2)
        draw.rectangle([box[0]-region[0],box[1]-region[1],box[2]-region[0],box[3]-region[1]],outline='#1874d1',width=2)
        name='assets/'+c['review_id']+'-context.png';context.save(ROOT/name)
        # Full-page preview locates the questioned crop. Exact original is linked separately.
        full=image.copy();draw=ImageDraw.Draw(full)
        draw.rectangle(box,outline='#1874d1',width=max(3,int(w/350)))
        full.thumbnail((1050,1400));full_name='assets/'+c['review_id']+'-page.png';full.save(ROOT/full_name)
    c['assets']={'original':original,'crop':crop,'context':name,'page_preview':full_name}
    if c['coordinate_space']=='processed':
        c['assets']['processed']=asset_copy(context_source,digest(context_source))
    c['context_rectangle']=region


if __name__=='__main__':
    build()
