"""Publish region experiments and draft annotation material without inventing ground truth."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import unicodedata

from src.evaluation.region_pipeline import ROOT,EXPERIMENT,TRAINING,read,save,sha
from src.evaluation.region_geometry import anchor_box,validate_annotations
from src.evaluation.ocr_metrics import score,aggregate,normalize
from src.evaluation.shared_benchmark_report import pdf_report

NAMES={'full_page':'전체 페이지','semantic_regions':'의미 영역 후보','coverage_tiles':'전체 범위 3타일'}


def normalized_positions(text):
    text=unicodedata.normalize('NFC',text);output=[];positions=[];space=False
    for index,char in enumerate(text):
        if char.isspace():
            if output and not space:output.append(' ');positions.append(index)
            space=True
        else:output.append(char);positions.append(index);space=False
    if output and output[-1]==' ':output.pop();positions.pop()
    return ''.join(output),positions,text


def suggestions(reference,ocr,regions):
    """Map known page transcription spans to predicted OCR positions for review only."""
    from rapidfuzz.distance import Levenshtein
    gt,mapping,source=normalized_positions(reference);hyp=[];lines=[];offset=0
    for line in ocr.get('lines',[]):
        text=normalize(line.get('text',''));box=anchor_box(line)
        if not text:continue
        if hyp:offset+=1
        lines.append({'start':offset,'end':offset+len(text),'bbox':box});hyp.append(text);offset+=len(text)
    hypothesis=' '.join(hyp);opcodes=Levenshtein.opcodes(gt,hypothesis);result={}
    for region in regions:
        b=region['bbox'];selected=[line for line in lines if line['bbox'] and b[0]<=(line['bbox'][0]+line['bbox'][2])/2<=b[2] and b[1]<=(line['bbox'][1]+line['bbox'][3])/2<=b[3]]
        spans=[];matched=0
        for line in selected:
            for tag,a,z,c,d in opcodes:
                if tag!='equal':continue
                start=max(line['start'],c);end=min(line['end'],d)
                if end>start:spans.append((a+start-c,a+end-c));matched+=end-start
        if not spans:continue
        start=min(s[0] for s in spans);end=max(s[1] for s in spans);hyp_chars=sum(s['end']-s['start'] for s in selected)
        if matched<12 or matched/max(1,end-start)<.35 or matched/max(1,hyp_chars)<.30:continue
        raw_start=mapping[start];raw_end=mapping[end-1]+1
        result[region['id']]={'suggested_text':source[raw_start:raw_end],
            'suggestion_source':'Automatic alignment of verified whole-page text to predicted OCR coordinates; NOT verified region ground truth',
            'reference_nfc_span':[raw_start,raw_end],'matched_characters':matched,
            'reference_span_anchor_coverage':matched/max(1,end-start)}
    return result


def metrics(data,inventory,mode):
    refs={s['id']:s['text'] for s in inventory['samples']};pages=data['samples'];variants={k:[] for k in ['baseline','raster','ordered','dedup','guarded']}
    details=[]
    for p in pages:
        result=p['modes'][mode];base=p['baseline'].get('prediction','');crop=bool(result['crops'])
        texts={'baseline':base,'raster':result['raster_text'] if crop else base,
            'ordered':result['ordered_text'] if crop else base,'dedup':result['dedup_text'] if crop else base,'guarded':result['prediction']}
        scores={k:score(refs[p['id']],v) for k,v in texts.items()}
        for k,v in scores.items():variants[k].append(v)
        details.append({'id':p['id'],'baseline':p['baseline'],'region':result,'scores':scores,
            'cer_reduction_pp':100*(scores['baseline']['cer']-scores['guarded']['cer'])})
    summary={k:aggregate(v) for k,v in variants.items()}
    summary.update(pages=len(pages),outcomes={'improved':sum(x['cer_reduction_pp']>0 for x in details),
        'worsened':sum(x['cer_reduction_pp']<0 for x in details),'unchanged':sum(x['cer_reduction_pp']==0 for x in details)},
        fallback_pages=sum(bool(p['modes'][mode]['fallback_reasons']) for p in pages),
        fallback_reasons=dict(Counter(reason for p in pages for reason in p['modes'][mode]['fallback_reasons'])),
        removed_boundary_duplicates=sum(len(p['modes'][mode]['removed_duplicates']) for p in pages),
        median_baseline_seconds=statistics.median(p['baseline']['seconds'] for p in pages),
        median_region_seconds=statistics.median(p['modes'][mode]['seconds'] for p in pages),
        mean_crops=statistics.mean(len(p['modes'][mode]['crops']) for p in pages),
        mean_crop_generated_tokens=statistics.mean(p['modes'][mode]['generated_tokens'] for p in pages),
        mean_baseline_generated_tokens=statistics.mean(p['baseline'].get('generated_tokens',0) for p in pages),
        crop_status_counts=dict(Counter(c['status'] for p in pages for c in p['modes'][mode]['crops'])))
    return {'summary':summary,'samples':details}


def package(out,destination):
    out,destination=Path(out).resolve(),Path(destination).resolve();inventory=read(out/'inventory.json');protocol=read(out/'protocol.json');selection=read(out/'selection.json')
    validation=read(out/'validation_results.json');test=read(out/'test_results.json')
    for field in ['execution_source_sha256','geometry_source_sha256']:
        if validation[field]!=test[field]:raise ValueError('Validation and test used different inference code')
    if test['execution_source_sha256']!=sha(Path(__file__).with_name('region_pipeline.py')) or test['geometry_source_sha256']!=sha(Path(__file__).with_name('region_geometry.py')):
        raise ValueError('Inference code differs from the frozen execution; restore its source snapshot before reporting')
    if sha(out/'validation_results.json')!=selection['validation_results_sha256']:raise ValueError('Validation changed after selection')
    if sha(out/'protocol.json')!=selection['protocol_sha256']:raise ValueError('Protocol changed after selection')
    for split,data in [('validation',validation),('test',test)]:
        expected={s['id'] for s in inventory['samples'] if s['split']==split}
        if len(data['samples'])!=len(expected) or {s['id'] for s in data['samples']}!=expected:raise ValueError('Incomplete or duplicate experiment samples')
    diagnostics={'protocol':protocol,'selection':selection,'validation':{m:metrics(validation,inventory,m) for m in protocol['modes']},
        'test':{selection['selected_candidate']:metrics(test,inventory,selection['selected_candidate'])},
        'provenance':{'protocol_sha256':sha(out/'protocol.json'),'split_sha256':inventory['split_sha256'],
            'validation_results_sha256':sha(out/'validation_results.json'),'test_results_sha256':sha(out/'test_results.json'),
            'execution_source_sha256':test['execution_source_sha256'],'geometry_source_sha256':test['geometry_source_sha256']}}
    # Post-hoc validation-only cause probe. Never feed this result back into the
    # frozen selection or apply it to the reused test as a new confirmatory result.
    from src.evaluation.region_geometry import stitch
    refs={s['id']:s['text'] for s in inventory['samples']};probe=[];removed=0;worsened=0
    for p in validation['samples']:
        r=p['modes']['semantic_regions'];kept=[c for c in r['crops'] if not set(c['kinds']) <= {'header','footer'}]
        removed+=len(r['crops'])-len(kept)
        text=p['baseline'].get('prediction','') if r['fallback_reasons'] or not kept else stitch(kept)[0]
        result=score(refs[p['id']],text);probe.append(result);worsened+=result['cer']>p['baseline']['score']['cer']
    diagnostics['exploratory_validation_margin_probe']={'posthoc':True,'used_for_selection':False,
        'rule':'Drop only pure detector header/footer crops from cached outputs; no GT-dependent mask; retain existing fallback.',
        'metrics':aggregate(probe),'removed_crops':removed,'worsened_pages':worsened,'test_applied':False}
    lookup={p['id']:p for data in [validation,test] for p in data['samples']};pages=[];labels=[]
    (destination/'review-images').mkdir(parents=True,exist_ok=True)
    asset_manifest=read(ROOT/'labeling/data/assets.manifest.json');assets={a['id']:a for a in asset_manifest['images']}
    suggestion_count=0
    for sample in inventory['samples']:
        identity=sample['id'];layout=read(out/'layout'/f'{identity}.json');regions=[dict(r) for r in layout['regions']]
        ocr_path=ROOT/'data/benchmark/shared_labels_20261023/results'/identity/'ocr.json'
        proposed=suggestions(sample['text'],read(ocr_path) if ocr_path.exists() else {},regions)
        for r in regions:
            if r['id'] in proposed:r.update(proposed[r['id']]);suggestion_count+=1
        label={'id':identity,'image_sha256':sample['sha256'],'width':sample['width'],'height':sample['height'],
            'status':'draft','reviewer':'','human_confirmed':False,'regions':regions}
        labels.append(label)
        asset=assets.get(identity);target=destination/'review-images'/f'{identity}.webp'
        if asset and asset['source_sha256']==sample['sha256']:
            source=ROOT/'labeling/assets'/asset['file']
            if sha(source)!=asset['sha256']:raise ValueError('Review asset changed')
            if not target.exists():shutil.copy2(source,target)
        else:
            from PIL import Image
            if not target.exists():
                with Image.open(ROOT/sample['image']) as im:im.convert('RGB').save(target,'WEBP',quality=85)
        record=lookup.get(identity);mode=selection['selected_candidate']
        result=record['modes'].get(mode) if record else None
        pages.append({**sample,'image':f'review-images/{identity}.webp',
            'baseline_text':record['baseline'].get('prediction') if record else None,'region_text':result['prediction'] if result else None})
    annotations={'version':1,'source_split_sha256':inventory['split_sha256'],'source':'Machine region proposals with page-reference alignment suggestions; explicit human verification required','samples':labels}
    validate_annotations(annotations,inventory)
    diagnostics['annotation_status']={'pages':len(labels),'regions':sum(len(s['regions']) for s in labels),
        'reference_aligned_suggestions':suggestion_count,'human_verified_pages':0,'supervised_region_training_run':False}
    save(destination/'region-diagnostics.json',diagnostics);save(destination/'region-annotations.template.json',annotations)
    save(out/'annotation_drafts.json',annotations)
    review={'split_sha256':inventory['split_sha256'],'pages':pages,'annotations':annotations}
    def html_data(value):return json.dumps(value,ensure_ascii=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    folder=Path(__file__).with_name('templates')
    (destination/'region-review.html').write_text((folder/'region_review.html').read_text().replace('__DATA__',html_data(review)))
    refs={s['id']:s for s in pages}
    for section in ['validation','test']:
        for mode,result in diagnostics[section].items():
            for page in result['samples']:
                source=refs[page['id']];page['image']=source['image'];page['reference']=source['text'];page['notes']=source.get('notes','');page['width']=source['width'];page['height']=source['height']
    save(destination/'region-diagnostics.json',diagnostics)
    plots(diagnostics,destination);lines=report(diagnostics,out,destination)
    (destination/'regions.html').write_text((folder/'regions.html').read_text().replace('__DATA__',html_data(diagnostics)))
    import csv
    rows=[]
    for split in ['validation','test']:
        for mode,result in diagnostics[split].items():
            for p in result['samples']:
                rows.append({'split':split,'mode':mode,'id':p['id'],'baseline_cer':p['scores']['baseline']['cer'],
                    'raster_cer':p['scores']['raster']['cer'],'ordered_cer':p['scores']['ordered']['cer'],
                    'dedup_cer':p['scores']['dedup']['cer'],'guarded_cer':p['scores']['guarded']['cer'],
                    'fallback':bool(p['region']['fallback_reasons']),'crops':len(p['region']['crops']),
                    'baseline_seconds':p['baseline']['seconds'],'region_seconds':p['region']['seconds']})
    with (destination/'region-comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for name in ['REGION_REPORT.md','REGION_REPORT.pdf','region-diagnostics.json','region-comparison.csv']:
        shutil.copy2(destination/name,out/name)
    shutil.copy2(destination/'REGION_REPORT.md',ROOT/'docs/HYBRIDOCR_REGIONS_2026-10-25.md')
    print(json.dumps({'selection':selection['default_policy'],'annotations':diagnostics['annotation_status'],
        'test':{m:{k:r['summary'][k] for k in ['baseline','guarded','outcomes','fallback_pages']} for m,r in diagnostics['test'].items()}},ensure_ascii=False,indent=2))


def report(data,out,destination):
    s=data['selection'];a=data['annotation_status'];selected=s['selected_candidate'];test=data['test'][selected]['summary'];pct=lambda x:f'{x*100:.2f}%'
    lines=['# 영역별 Qwen 전사 실험 및 영역 정답 검수','',
        f'판정: {"영역 후보 채택" if s["adopted"] else "채택 보류 — 전체 페이지 전사 유지"}. 검증에서 고른 진단 후보: {NAMES[selected]}.','',
        '## 검증 25장 결과','', '|방식|CER micro|WER micro|중앙값 단계 시간|','|---|---:|---:|---:|']
    baseline=next(iter(data['validation'].values()))['summary']
    lines.append(f'|전체 페이지|{pct(baseline["baseline"]["cer_micro"])}|{pct(baseline["baseline"]["wer_micro"])}|{baseline["median_baseline_seconds"]:.2f}초|')
    for mode,result in data['validation'].items():
        m=result['summary'];lines.append(f'|{NAMES[mode]} + 안전장치|{pct(m["guarded"]["cer_micro"])}|{pct(m["guarded"]["wer_micro"])}|{m["median_region_seconds"]:.2f}초|')
    lines+=['','사전 채택 기준: 검증 micro CER 1%p 이상 감소, 악화 문서 비율 20% 이하, 중앙값 단계 시간 3배 이하를 모두 충족해야 한다. 두 후보 중 검증 CER가 낮은 후보를 선택하되 기준 미달이면 전체 페이지를 기본으로 유지한다. 기존 평가 24장의 수치를 보고 기준을 바꾸지 않았다.','',
        '## 재사용 평가 24장 진단','', '|방식|CER micro|WER micro|중앙값 단계 시간|','|---|---:|---:|---:|',
        f'|전체 페이지|{pct(test["baseline"]["cer_micro"])}|{pct(test["baseline"]["wer_micro"])}|{test["median_baseline_seconds"]:.2f}초|',
        f'|{NAMES[selected]} + 안전장치|{pct(test["guarded"]["cer_micro"])}|{pct(test["guarded"]["wer_micro"])}|{test["median_region_seconds"]:.2f}초|','',
        f'개선 {test["outcomes"]["improved"]}장, 악화 {test["outcomes"]["worsened"]}장, 동일 {test["outcomes"]["unchanged"]}장. 전체 페이지 fallback {test["fallback_pages"]}장. 경계 중복 제거 {test["removed_boundary_duplicates"]}건. 이 결과는 이미 관찰한 24장의 재사용 진단이며 새로운 외부 검증이 아니다.','',
        '## 구현한 기능과 비교 분리','',
        '1. 로컬 PP-DocLayoutV3로 영역 유형·좌표·논리 읽기 순서 후보를 146장에 생성했다. 후보는 검수 전까지 draft다. 검출된 문단·수식·표 등은 인접 순서끼리 묶어 최대 10개 crop으로 처리한다. 원본 Paddle OCR 줄 중심이 90% 이상 포함되지 않으면 전체 페이지로 돌아간다. 이 커버리지는 모델 출력 기반 안전 검사이며 검출 정답이 아니다.','',
        '2. 별도 후보로 페이지 전체를 덮는 3개의 겹치는 가로 타일을 사용했다. 1/3·2/3 높이 부근에서 검출 상자를 덜 가르는 위치를 고르고, 경계 양쪽에 페이지 높이 2.5%의 여유를 둔다. 이 방식은 이미지 전체를 덮지만 다단 문서의 읽기 순서를 보장하지는 않는다.','',
        '3. 좌표 y/x 순 단순 결합, 모델의 논리 순서 결합, 경계 중복 제거, 안전장치 후 결과를 따로 보존했다. 중복 제거는 공간적으로 겹치는 인접 crop의 12자 이상 동일한 끝·시작 문구에만 적용했다. 공간이 다른 영역의 정상 반복 문장은 삭제하지 않는다. 제거한 문자열과 두 영역 ID를 기록했다.','',
        '4. crop 출력 실패·잘림·긴 연속 반복, 후보 누락 위험, 페이지 출력 토큰 예산 소진 시 전체 페이지 결과로 돌아간다. 모든 crop 출력과 원인도 남긴다. 정답을 보고 영역을 선택하거나 메모를 제거하지 않았다.','',
        '## 읽기 순서·중복 제거의 실제 변화','', '|분할 / 후보|단순 좌표 순 CER|논리 순서 CER|중복 제거 후 CER|','|---|---:|---:|---:|']
    for split in ['validation','test']:
        for mode,result in data[split].items():
            m=result['summary'];lines.append(f'|{split} / {NAMES[mode]}|{pct(m["raster"]["cer_micro"])}|{pct(m["ordered"]["cer_micro"])}|{pct(m["dedup"]["cer_micro"])}|')
    lines+=['','crop을 실행하지 않은 페이지는 위 표에서도 전체 페이지로 대체해 동일한 표본 수를 유지했다. 실행한 crop이 잘린 경우의 원문은 이 중간 비교에 그대로 포함하고 최종 안전장치와 구분했다. 중복 제거 건수가 0이면 이 실험에서 해당 규칙의 개선 효과를 관찰했다고 주장하지 않는다.','',
        '## 후속 원인 분석 — 검증 세트만 사용','',
        f'영역 결과가 페이지 여백의 header/footer를 추가 인식하는 사례가 있어, 저장된 검증 출력에서 순수 header/footer 유형 crop만 제외하는 사후 분석을 수행했다. {data["exploratory_validation_margin_probe"]["removed_crops"]}개 crop을 제외했을 때 CER는 {pct(data["exploratory_validation_margin_probe"]["metrics"]["cer_micro"])}이고 악화 문서는 {data["exploratory_validation_margin_probe"]["worsened_pages"]}/25장이다. 전체 페이지 {pct(baseline["baseline"]["cer_micro"])}보다 여전히 나쁘다. 이 분석은 사전 실험과 구분하며 후보 선택에 반영하거나 평가 24장에 새 확증 결과로 적용하지 않았다.','',
        '## 비용과 해석','',
        '같은 미세조정 Qwen 어댑터·NF4·greedy decoding·전사 지시를 사용했다. 전체 페이지 max pixels는 1,605,632이고 crop은 페이지당 목표 총량 최대 3배, crop당 최대 1,605,632다. 한 crop당 최대 3,072 생성 토큰, 한 페이지 crop 합계는 6,144토큰으로 제한했다. 더 큰 이미지·생성 예산이므로 정확도 변화와 함께 crop 수, 입력·출력·visual token 수를 JSON에 공개했다.','',
        '단계 시간은 모델 로딩을 제외한 추론 시간 합이다. 영역 검출 시간과 crop 생성 시간을 포함하고, 의미 영역 후보는 기존 Paddle OCR anchor 검사에 필요한 기록된 OCR 추론 시간도 더했다. fallback이면 전체 페이지 시간도 더했다. 기존 OCR은 캐시를 이용했고 그 추론 시간은 이전 실행의 관측값이므로, 이 합계는 새 운영 서버의 실측 end-to-end 지연시간이 아니다. crop 전처리 시간도 별도 기록했다.','',
        '검증에서 두 후보가 모두 악화됐다면 영역 방식 자체가 무의미하다는 결론이 아니라, 현재 페이지 전사로 학습한 모델·자동 영역·결합 규칙의 조합이 채택 기준을 통과하지 못했다는 뜻이다. 영역 crop으로 문맥이 줄고, 수식/표가 경계에서 나뉘거나 제외 메모를 추가 인식할 수 있다. 이들은 후속 확인할 가설이며 본 비교만으로 원인을 분리했다고 주장하지 않는다.','',
        '## 영역 정답 보완','',
        f'146장에 {a["regions"]}개 자동 영역 초안을 만들고, {a["reference_aligned_suggestions"]}개에는 기존 페이지 정답과 OCR 좌표의 자동 대응 초안을 추가했다. 이는 위치가 맞는지 확인해야 하는 제안이다. 생성 당시 사람 검수 완료는 {a["human_verified_pages"]}장이다. 페이지 정답의 verified 상태를 영역 정답으로 승계하지 않았다.','',
        '검수 웹에서 영역 그리기·이동·좌표 입력, 포함/제외, 순서 변경, 영역별 전사, 검수자·확인 표시와 JSON 가져오기/내보내기를 제공한다. 좌표 또는 전사가 바뀌면 검수 상태를 초안으로 되돌린다. 내보낸 verified 파일은 이미지 해시·좌표·중복 순서·전사·검수자 필드를 검증한 뒤에만 학습 데이터로 내보낼 수 있다.','',
        '**영역별 추가 지도학습은 아직 실행하지 않았다. 사람이 확인한 영역 정답이 없기 때문이다.** 자동 대응 초안이나 모델 출력을 정답으로 승격해 학습하지 않았다. export는 원래 페이지 단위 학습/검증/평가 분할을 유지해 같은 페이지 영역이 여러 세트에 섞이지 않게 한다.','',
        '## 다음 단계','',
        '우선 학습 세트에서 제외 영역과 문단·수식·표의 정확한 범위/순서를 검수한다. 수식 표기 규칙은 새 라벨 버전에서 고정하고 기존 strict 페이지 지표는 보존한다. 그다음 검수된 crop→영역 정답으로 추가 학습하고 검증 세트에서만 규칙/체크포인트를 선택한다. 기존 24장은 계속 진단용으로 쓰고 별도 필기자·노트의 새 평가 세트를 확보해야 한다.','',
        '## 재현 및 산출물','', '```bash','cd /home/user/Desktop/RADU/HybridOCR',
        '.venv/bin/python -m src.evaluation.region_pipeline pipeline',
        '.venv/bin/python -m src.evaluation.region_reporting',
        '# 검수 JSON을 내려받은 후 verified 영역만 학습용 분할로 내보내기',
        '.venv/bin/python -m src.evaluation.region_pipeline export-labels --annotations /path/to/hybridocr-region-annotations.json --destination data/benchmark/regions_v2/verified_region_dataset.json','```','',
        '실험 폴더: data/benchmark/regions_v2/. protocol.json·selection.json은 고정 규칙과 검증 선택을 보존한다. layout/는 146장 자동 후보, validation_results.json·test_results.json은 모델 원문/좌표/시간/오류 수, logs/는 실행 로그다.','',
        'region-annotations.template.json은 미검수 초안이며, region-diagnostics.json·region-comparison.csv는 정량 비교다. 전체 페이지 정답과 이전 학습·평가 결과는 수정하지 않았다.','',
        '레이아웃 API 근거: https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/module_usage/layout_analysis.en.md','',
        '검증 결과 SHA-256: '+data['provenance']['validation_results_sha256'],
        '선택 규칙 SHA-256: '+data['provenance']['protocol_sha256']]
    (destination/'REGION_REPORT.md').write_text('\n'.join(lines));pdf_report(lines,destination/'REGION_REPORT.pdf');return lines


def plots(data,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    val=data['validation'];first=next(iter(val.values()))['summary'];values=[first['baseline']['cer_micro']]+[v['summary']['guarded']['cer_micro'] for v in val.values()]
    axes[0].bar(['Whole page','Semantic regions','Coverage tiles'],[v*100 for v in values],color=['#4c72b0','#b7844b','#157564']);axes[0].set_title('Validation (n=25), lower is better')
    test=next(iter(data['test'].values()))['summary'];axes[1].bar(['Whole page','Selected candidate'],[test['baseline']['cer_micro']*100,test['guarded']['cer_micro']*100],color=['#4c72b0','#b7844b']);axes[1].set_title('Reused diagnostic test (n=24)')
    for ax in axes:
        ax.set_ylabel('Strict micro CER (%)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.margins(y=.2)
        for bars in ax.containers:ax.bar_label(bars,fmt='%.2f',padding=3)
    fig.suptitle('Region transcription: validation-gated comparison, no oracle masks')
    fig.savefig(destination/'regions-comparison.png',dpi=180);fig.savefig(destination/'regions-comparison.svg');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=EXPERIMENT);parser.add_argument('--destination',type=Path,default=ROOT.parent/'hybridocr-comparison-site/dist');args=parser.parse_args();package(args.output,args.destination)
