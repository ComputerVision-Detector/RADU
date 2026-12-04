"""Reporting only: predeclared case sensitivity diagnostic and paired page CI."""
import collections, hashlib, importlib.util, json, random, subprocess
from pathlib import Path
import sys

root=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('experiment',root/'experiment.py')
exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)
read=exp.read;save=exp.save;score=exp.score
metrics=read(root/'metrics.json');cases=read(root/'region-evaluation.json');pages=read(root/'page-evaluation.json')
assert read(root/'pre-generation-audit.json')['additional_sensitivity'].startswith('casefold CER')
secondary={};changes={};confidence={};strata={}
for dataset in ['fc_a','hdbpmn']:
    subset=[c for c in cases if c['dataset']==dataset]
    secondary[dataset]={arm:score([(c['reference'].casefold(),c[arm].casefold()) for c in subset]) for arm in ['base','lora']}
    changes[dataset]={'improved':sum(c['lora_errors']<c['base_errors'] for c in subset),'worsened':sum(c['lora_errors']>c['base_errors'] for c in subset),'same_error_count':sum(c['lora_errors']==c['base_errors'] for c in subset),'different_output':sum(c['base']!=c['lora'] for c in subset)}
    page_subset=[p for p in pages if p['dataset']==dataset]
    rng=random.Random(42);samples=[]
    for _ in range(2000):
        chosen=[page_subset[rng.randrange(len(page_subset))] for _ in page_subset]
        units=sum(p['metrics']['gt_base']['reference_units'] for p in chosen)
        delta=sum(p['metrics']['gt_base']['errors']-p['metrics']['gt_lora']['errors'] for p in chosen)
        samples.append(delta/units)
    samples.sort();confidence[dataset]={'bootstrap_pages':len(page_subset),'replicates':2000,'seed':42,'delta_definition':'base CER minus LoRA CER; positive favors LoRA','percentile_95_interval':[samples[49],samples[1949]],'scope':'paired page resampling, descriptive for these public test pages, not writer independence'}
for direction,subset in [('horizontal',[c for c in cases if c['dataset']=='hdbpmn' and c.get('direction')=='lr']),('other_direction',[c for c in cases if c['dataset']=='hdbpmn' and c.get('direction')!='lr'])]:
    strata[direction]={arm:score([(c['reference'],c[arm]) for c in subset]) for arm in ['base','lora']}
zero_pages={p['id'] for p in pages if p['gt_regions']==0}
zero_diagnostics={}
for arm in ['base','lora']:
    output=[r for r in exp.rows(root/f'{arm}.predictions.jsonl') if r['scope']=='det' and r['page_id'] in zero_pages and exp.normalize(r['text'])]
    zero_diagnostics[arm]={'nonempty_regions':len(output),'pages_with_nonempty_output':len({r['page_id'] for r in output}),'generated_characters':sum(len(exp.normalize(r['text'])) for r in output),'scope':'14 pages with zero native text GT; outputs are candidates for review, not automatically confirmed false positives'}
result={'casefold_sensitivity':secondary,'paired_page_bootstrap':confidence,'region_changes':changes,'hdbpmn_direction_strata':strata,'zero_text_gt_page_diagnostics':zero_diagnostics}
save(root/'supplemental-metrics.json',result)
runtime=read(root/'inference-runtime.json')
def pct(v):return 'N/A' if v is None else f'{100*v:.4f}%'
lines=['# RADU test LoRA 추론·평가 결과','',
       '기존 선택 LoRA를 고정해 test 184장 전체를 처리했다. 새 학습과 운영 모델 교체는 하지 않았다.','',
       '문자 GT가 있는 170페이지의 4,616개 crop으로 인식 정확도를 계산했다. 나머지 fc_a 14페이지는 문자 전사 GT가 0개여서 CER은 N/A이며, 페이지 추론 출력과 별도 진단은 유지했다. 이 GT에는 한글 전사가 0개다.','',
       '## 정답 crop 인식 비교','',
       '| 데이터 | 평가 단위 | crop 수 | 정답 문자 수 | 원본 CER | LoRA CER | 원본 공백 제외 CER | LoRA 공백 제외 CER | 원본 완전 일치 | LoRA 완전 일치 |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for dataset,unit in [('fc_a','원본 문자 영역'),('hdbpmn','원본 단어')]:
    m=metrics['metrics']['gt'][dataset];b=m['base'];l=m['lora']
    lines.append(f"| {dataset} | {unit} | {b['samples']} | {b['reference_units']} | {pct(b['cer_micro'])} | {pct(l['cer_micro'])} | {pct(b['cer_no_space_micro'])} | {pct(l['cer_no_space_micro'])} | {pct(b['exact_match_rate'])} | {pct(l['exact_match_rate'])} |")
lines+=['','## 대소문자 민감도 진단','', '생성 전에 원본 라벨과 실제 글씨의 대소문자 차이가 확인돼 보조 지표를 사전 고정했다. 주 평가는 원래 전사를 그대로 유지한 대소문자 구분 CER이다.','', '| 데이터 | 원본 casefold CER | LoRA casefold CER |','|---|---:|---:|']
for dataset,m in secondary.items():lines.append(f"| {dataset} | {pct(m['base']['cer_micro'])} | {pct(m['lora']['cer_micro'])} |")
lines+=['','## 검출을 포함한 실제 페이지 출력','', 'PP-OCRv6 검출을 184장에 한 번 실행하고 동일 검출 crop을 양쪽 모델에 공급했다. 원본 RGB의 축 정렬 crop, 기본 검출 설정, 기존 y,x 순서를 유지했다.','', '| 데이터 | GT 영역 수 | 50% 이상 검출 박스에 포함된 GT | 미포함 GT | 검출 영역 수 | GT 미연결 검출 수 |','|---|---:|---:|---:|---:|---:|']
for dataset,c in metrics['coverage'].items():lines.append(f"| {dataset} | {c['gt_regions']} | {c['covered_gt']} | {c['missing_gt']} | {c['detections']} | {c['unmatched_detections']} |")
lines+=['','| 데이터 | GT가 연결된 검출 영역 수 | 원본 조건부 CER | LoRA 조건부 CER |','|---|---:|---:|---:|']
for dataset,m in metrics['metrics']['det_associated'].items():lines.append(f"| {dataset} | {m['base']['samples']} | {pct(m['base']['cer_micro'])} | {pct(m['lora']['cer_micro'])} |")
lines+=['','이 조건부 CER은 미검출 GT와 GT 미연결 검출을 포함하지 않는다. 따라서 전체 페이지 end-to-end CER이나 완전한 실사용 정확도로 해석하지 않는다. 미연결 검출은 모두 FP로 단정하지 않는다. 단어 GT와 줄 검출의 단위 차이 때문에 단순 1:1 IoU F1도 보고하지 않는다.','',
       '## 실행·검증','',f"- 양쪽 모델 각각 {runtime['base']['calls']:,} crop, 총 {sum(r['calls'] for r in runtime.values()):,} 추론 호출.",
       f"- 원본 인식 wall time: {runtime['base']['seconds']:.2f}초; LoRA: {runtime['lora']['seconds']:.2f}초. 모델 적재·준비·검출·보고서 생성은 별도다.",
       f"- 추론 실패 및 생성 길이 제한: {json.dumps(metrics['prediction_counts'],ensure_ascii=False)}.",
       '- 모든 CER 오류 수를 기존 RapidFuzz editops와 별도 동적계획법 거리로 교차 검산했다.',
       '- test manifest, 원본 이미지, 원본 라벨, 모델·adapter·추론 코드의 SHA256을 전후 대조했다.',
       '- GT crop과 검출 crop 모두 OCR:, batch1, 입력마다 seed42, BF16/SDPA, greedy/beams1, max_new_tokens128, pixels112896–200704를 사용했다.',
       '- 최초 LoRA 선택은 유지했다. 추가 optimizer step 0, 새 다운로드 0, 유료 서비스 0.',
       '', '## 문자 GT가 없는 14페이지','', '```json',json.dumps(zero_diagnostics,ensure_ascii=False,indent=2),'```',
       '', '## 해석 범위','',
       '- fc_a와 hdBPMN의 공개 영문 도식 자료에 대한 적용성 평가다. 한글 필기나 모든 RADU 사용자 문서로 일반화하지 않는다.',
       '- 원본 제공자의 전사·범위·좌표에 의존한다. 새 독립 인간 검수를 완료한 GT로 표현하지 않는다.',
       '- 회전 단어와 기호를 제외하거나 출력에 맞게 crop/정답을 수정하지 않았다.',
       '- 기존 OCR 학습/validation/test와 기록된 원본 SHA256 교집합은 0이다. 유사 이미지·필자 독립·사전학습 오염은 확인하지 않았다.',
       '- 실제 페이지 경로는 PP-OCRv6 검출 + 고정 crop + LoRA OCR이다. 기존 PaddleX Spotting 전체 경로의 동등한 교체 평가가 아니다.',
       '- 전체 184페이지 출력은 report/index.html, 전 영역 수치는 regions.csv와 region-evaluation.json, 페이지 분모는 pages.csv와 page-evaluation.json에 보존했다.',
       '', '## 페이지 단위 paired bootstrap','', '```json',json.dumps(confidence,ensure_ascii=False,indent=2),'```',
       '', '## 영역별 변화','', '```json',json.dumps(changes,ensure_ascii=False,indent=2),'```']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'secondary':secondary,'changes':changes,'confidence':confidence},ensure_ascii=False))
