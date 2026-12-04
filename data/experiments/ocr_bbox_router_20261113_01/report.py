"""Measured report and searchable full-case viewer; no selection or model changes."""
import collections,hashlib,json,pathlib,shutil
from analyze import read,lines,save,ROOT
NAMES={'mixed':'한글·혼합','fc_a':'FC-A','hdbpmn':'hdBPMN'}
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
assets={}
def asset(path):
    if path in assets:return assets[path]
    p=pathlib.Path(path);h=hashlib.sha256(p.read_bytes()).hexdigest();name=h+p.suffix.lower()
    for old in ['ocr_radu_mixed_lora_20261113_01','ocr_layout_guard_refinement_20261113_01','ocr_multiline_comparison_20261112_01']:
        if (ROOT.parent/old/'assets'/name).exists():
            result='../'+old+'/assets/'+name;assets[path]=result;return result
    target=ROOT/'assets'/name
    if not target.exists():shutil.copyfile(p,target)
    result='assets/'+name;assets[path]=result;return result
def main():
    (ROOT/'assets').mkdir(exist_ok=True);q=read('paired-analysis.json');t=read('timing-analysis.json');sel=read('validation-selection.json');policy=read('policy.json');form=read('formula-analysis.json')
    test=q['test']['groups'];a=test['native|mixed|all']['methods'];public=[test['native|'+d+'|all']['methods'] for d in ['fc_a','hdbpmn']]
    safe=a['router']['errors']<=a['parent']['errors'] and a['router']['exact']>=a['parent']['exact']
    k=read('test-evaluation.json')['metrics'];safe=safe and k['router']['native|mixed|all']['korean_errors']<=k['parent']['native|mixed|all']['korean_errors']
    improved=all(x['router']['errors']<x['parent']['errors'] for x in public)
    verdict='공개 도식에서 개선했으나 한글·혼합 회귀가 있어 범용 기본값 전환은 보류합니다.' if not safe else ('한글·혼합 성능을 유지하며 공개 도식에서 개선했습니다. 선택형 후보로 사용할 근거가 생겼습니다.' if improved else '도메인별 이득이 제한적이므로 기존 기본값을 유지합니다.')
    tables={};stats=[]
    for phase in ['validation','test']:
        md=['| 입력·영역 | 평가 가능 / 전체 | GT 문자 | 기존 CER | 추가 LoRA 고정 | 라우터 CER | 정확 일치 기존→라우터 |','|---|---:|---:|---:|---:|---:|---:|']
        for g,v in q[phase]['groups'].items():
            scope,d,tier=g.split('|');stats.append(dict(phase=phase,scope=scope,domain=d,tier=tier,**v))
            if tier!='all':continue
            m=v['methods'];md.append('| '+('native' if scope=='native' else '고정 검출')+' '+NAMES[d]+' | '+f'{v["valid"]} / {v["inputs"]}'+' | '+str(m['parent']['chars'])+' | '+' | '.join(pct(m[x]['cer']) for x in ['parent','diagram','router'])+' | '+str(m['parent']['exact'])+'→'+str(m['router']['exact'])+' |')
        tables[phase]='\n'.join(md)
    cases=[]
    for phase in ['validation','test']:
        for r in lines(phase+'-case-results.jsonl'):
            cases.append(dict(id=r['key'],phase=phase,scope=r['scope'],domain=r['domain'],gt=r['reference'],texts=r['texts'],scores=r['scores'],
                expert=r['expert'],probability=r['probability'],hangul_score=r['hangul_score'],routing_harm=r['routing_harm'],missed_gain=r['missed_gain'],harmful_diagram=r['harmful_diagram'],
                scope_kind=r['scope_kind'],scope_risks=r['scope_risks'],scope_clean=r['scope_clean'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image'])))
    fc=[]
    for r in lines('formula-case-results.jsonl'):
        fc.append(dict(id=r['key'],phase=r['phase'],scope='formula',domain=r['domain'],gt=r['reference'],texts=r['texts'],scores={},
            expert='base / LoRA 비활성',scope_kind=r['formula_stratum'],scope_risks=['구조 GT 없음; 수식 후보·코드 혼재'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image']),limits=r['limits'],seconds=r['seconds']))
    choice=['| test 입력·영역 | 서로 오류수가 다른 bbox | 더 나쁜 expert 선택 | 이득 누락 / 피해 전환 | CER N/A |','|---|---:|---:|---:|---:|']
    intervals=[]
    for g,v in test.items():
        if not g.endswith('|all'):continue
        ch=v['choice'];choice.append('| '+g.removesuffix('|all').replace('|',' / ')+' | '+str(ch['unequal_experts'])+' | '+str(ch['harm'])+' | '+str(ch['missed_gain'])+' / '+str(ch['harmful_diagram'])+' | '+str(v['CER_NA'])+' |')
        ci=v['delta_CER_bootstrap']
        if ci:intervals.append('- '+g+': 라우터−기존 CER 95% 구간 '+f'{100*ci["router"]["low"]:+.2f} ~ {100*ci["router"]["high"]:+.2f}%p ({ci["groups"]}그룹)')
    hot=t['hot']['all'];A,R=[hot['modes'][m] for m in ['parent','router']];cold=t['cold']
    stages={n:read(n) for n in ['validation-runtime.json','validation-rebind-runtime.json','benchmark-runtime.json','formula-runtime.json']}
    failures=read('refresh-storage-failure/validation-rebind-runtime.json')
    resources=dict(neural_calls=sum(v['calls'] for v in stages.values())+sum(r['boxes'] for r in read('cold-runtime.json'))+failures['calls'],
        LoRA_optimizer_steps=0,GT_edits=0,package_installs=0,paid_resources=0,shared_app_changes=0,
        peak_torch_allocated=max([r['resource']['peak_allocated'] for r in stages.values()]+[read(r['output'])['resource']['peak_allocated'] for r in read('cold-runtime.json')]),
        disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,notes='Includes cached-parity sentinels and the preserved storage-error attempt. GPU peaks are allocation snapshots; PSI/RAM at stage boundaries, not a continuous profiler.')
    save('resource-summary.json',resources)
    binding=read('binding.json');formula_md=['| split·후보 유형 | 수 | OCR 원문 일치 | 수식 프롬프트 원문 일치 | 수식 cap/실패 |','|---|---:|---:|---:|---:|']
    for g,v in form['groups'].items():formula_md.append('| '+g.replace('|',' / ')+' | '+str(v['cases'])+' | '+str(v['ocr']['exact'])+' | '+str(v['formula']['exact'])+' | '+str(v['formula']['limits'])+'/'+str(v['formula']['failures'])+' |')
    data=dict(summary=verdict,policy=policy,stats=stats,cases=cases,formula=fc,timing=t,names=NAMES,resources=resources)
    (ROOT/'comparison-data.js').write_text('window.RADU_REPORT='+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+';\n')
    det_valid=sum(v['valid'] for g,v in test.items() if g.startswith('detected|') and g.endswith('|all'));det_na=4550-det_valid
    choice_md='\n'.join(choice);interval_md='\n'.join(intervals);formula_table='\n'.join(formula_md)
    text=f'''# 두 고정 LoRA의 bbox 분류·라우팅 검증

2026-11-13 Asia/Seoul. **{verdict}** [모든 bbox·원본·crop·GT·OCR 비교](comparison.html). 구현은 이 실험 폴더의 선택형 callable/CLI다. 기존 RADU 웹·검출·crop·읽기 순서·기본 OCR 경로는 수정하지 않았다.

## 고정한 모델과 입력

기존 LoRA SHA256 `{binding['parent_sha256']}`, 추가 학습 도식 후보 `{binding['selected_adapter_sha256']}`. base·processor·기존 코드와 데이터의 해시는 source-lock/exec-lock/selection-lock에 고정했다. 본 라운드 LoRA optimizer step **0**, GT 수정 **0**. 모델은 base 하나에 두 adapter를 올리고 bbox당 하나만 활성화한다. batch1, OCR:, seed42, greedy, BF16/SDPA, max_new_tokens128, pixels112896/200704, sequence768을 유지했다. adapter 묶음 실행 후 원래 bbox 순서를 복원한다.

train11875 crop만으로 작은 CPU 선형 분류기 두 개를 학습했다. 주 분류기는 도식 출처와 기존 필기 출처의 proxy, 보조 분류기는 train 전사의 한글 포함 여부다. 추론에는 RGB 픽셀만 사용한다. ID·경로·GT·OCR 출력·출처는 특징으로 쓰지 않는다. 이 분류기는 수식/영어/한국어의 완전한 의미 분류기가 아니며 source 스타일 shortcut의 가능성이 있다. 분류 정확도 대신 잘못된 expert 선택까지 포함한 최종 OCR로 평가했다.

validation 첫10정책은 한글-only239→242오류로 실패했다. test 실행 전에 shape-only 한글 보조 head를 추가하고 30개 bounded 정책을 비교했다. 그 결과 source 점수≥{policy['threshold']}, 가로세로비≤{policy['max_aspect']}, 한글 의심 점수≤{policy['max_hangul']}일 때만 추가 LoRA를 선택하도록 고정했다. 그 외에는 기존 LoRA로 돌아간다. 원 점수는 보정된 정답 확률이 아니다. 수정 전 코드·실패 결과도 validation-proxy-only에 보존했다. validation을 통한 설계 탐색이며 test를 보고 기준을 바꾸지 않았다.

원본 파일 해시와 제공된 공개 writer 그룹에서 train/eval 중복0을 재검증했다. 기존 필기 자료의 필자 독립성, 변형·template·사전학습 누수까지 증명하지 않는다. 이 test는 앞선 실험에서 이미 살펴본 탐색 test다.

## OCR 성능

CER는 NFC·공백 연속 정규화 후 문자 편집거리/GT 문자 수다. 공간 단위가 다른 native 행/영역/단어와 검출 crop을 합산한 전체 CER는 만들지 않았다. 아래 모든 오분류·해로운 전환·개선 누락을 포함한다. clean/risk 별 수치·공백 제외 CER·GT-oracle·전체 사례는 paired-analysis.json과 viewer에 있다.

**Validation — 기준 선택에 사용**

{tables['validation']}

**Test — 기준 고정 후 비교**

{tables['test']}

native test4851개는 같은 고정 입력/설정으로 생성한 두 expert 출력의 replay에 새 픽셀 분류를 적용했다. 검출 test4550 bbox/183개 비어 있지 않은 페이지는 기존·라우터를 **실제로 각각 새 추론**했다. 선택하지 않은 expert 출력은 정책 잠금 후 진단용으로만 보충했다. validation은 native4739+검출767이다.

한글-only test 오류는415/2563문자로 동일했다. 한글·혼합 전체의675→676오류는 `hf-0008 / line-4ef06ee1-ee25-4927-b6c9-89145d196095`의 영문 약어 전환 한 곳이다. GT `├ RoPE`, 기존 `- Rope`(3오류), 라우터 `to Role`(4오류)였다. 이는 +0.023%p의 작은 회귀이고 범용 채택의 사전 비회귀 조건은 충족하지 못했다. 이미 test를 본 뒤 이 사례에 맞춰 기준을 고치지 않았다.

검출 test의 문자 CER는 연결/범위가 유효한 **{det_valid} /4550**개만 계산한다. 나머지{det_na}개는 부분·다중·미연결 등의 기존 범위 판정에 따라 N/A이며 실패 수·시간·선택 분모에서 빠지지 않는다. validation 검출은192 /767개, N/A575개다. 빈 검출 페이지와 검출 누락에 대한 page 전체 성능이나 detector precision을 이 평가로 주장하지 않는다. 기존 GT는 수정하지 않았다.

## 잘못된 expert 선택

{choice_md}

두 expert의 오류수가 같은 bbox는 선택 오류 분모에서 제외한다. `이득 누락`은 기존 LoRA를 골랐으나 다른 LoRA가 더 나은 경우, `피해 전환`은 추가 LoRA를 골라 기존보다 나빠진 경우다. source-proxy 출처 분류 정확도는 최적 expert 선택 정확도와 다르다. GT-oracle는 배포할 수 없는 진단용 하한이다.

{interval_md}

공개 데이터는 제공된 writer group, 기존 필기는 원본 페이지 단위로 paired bootstrap5000회를 계산했다. 작은 영역·한글-only의 유의미한 개선이나 새 필자 일반화를 이 구간만으로 보장하지 않는다. 반복 개발에서 쓴 데이터이므로 확증 검정으로 보지 않는다.

## 실제 처리 시간

동일 RTX4090, 4550 bbox/183페이지, 두 방식 모두 warmed resident base. 페이지별 hash로 AB/BA 순서를 정하고 각 방식의 adapter 상태를 따로 유지했다. 짝짓기 때문에 필요한 상태 복원은 timed request 밖이며 별도로 기록했다. 각 요청의 crop 읽기/해시, 픽셀 분류, adapter 전환, OCR, 직렬화·쓰기·flush를 포함한다. detector 자체·웹 큐·전송·페이지 렌더링 시간은 제외다.

- 기존: **{A['total_seconds']:.2f}초**, bbox당{1000*A['seconds_per_bbox']:.2f}ms, 페이지 중앙값{A['median_page_seconds']:.3f}초/p95 {A['p95_page_seconds']:.3f}초.
- 라우터: **{R['total_seconds']:.2f}초**, bbox당{1000*R['seconds_per_bbox']:.2f}ms, 페이지 중앙값{R['median_page_seconds']:.3f}초/p95 {R['p95_page_seconds']:.3f}초.
- 전체 요청 합 기준 **{100*(hot['total_ratio']-1):+.2f}%**, **{R['total_seconds']-A['total_seconds']:+.2f}초**. 라우터의 분류 합{R['classifier_seconds']:.2f}초, 전환 합{R['switch_seconds']:.2f}초. 출력 길이 차이에 따른 generation 시간도 포함하므로 이 차이를 분류기만의 비용으로 보지 않는다.
- 별도6페이지 cold subprocess: 기존 합{cold['parent']['process_wall_total']:.2f}초(중앙값{cold['parent']['process_wall_median']:.2f}), 라우터 합{cold['router']['process_wall_total']:.2f}초(중앙값{cold['router']['process_wall_median']:.2f}). parent는 adapter1개, router는2개를 적재했다. OS 파일 캐시는 지우지 않았다. 모델 적재/보존 검증까지 포함한 process wall이며 웹 서비스의 매 요청 비용이 아니다.

paired 페이지 시간 차이와 영역별 측정, peak CUDA/RAM/PSI는 timing-analysis.json·*-runtime.json에 있다. 실제 호출 총{resources['neural_calls']}회(보존된 저장 오류 시도12회 포함), peak torch allocated {resources['peak_torch_allocated']/2**30:.2f}GiB. 유료 자원/설치0. 자원 수치는 이 GPU의 실측이며 다른 GPU에 그대로 적용하지 않는다.

## 수식 경로를 별도로 검증한 결과

공식 [PaddleOCR-VL-1.6 모델 카드](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6#usage)는 `Formula Recognition:`을 지원한다. 이 경로는 두 LoRA를 모두 비활성화한 base로 검증했다. 최대48개를 사전 유형별 hash 선택했으나 실제 가능한 후보는 **{form['cases']}개**였으며 전체 목록·원 출력·crop을 viewer의 수식 탭에서 제공한다. OCR cap128 대 수식 cap512, 동일 낮은 pixel budget이다. prompt와 cap이 함께 달라지는 경로 비교이며 최고 품질 공식 benchmark 재현이 아니다.

{formula_table}

root/fraction·operator 후보에는 코드/일반 문구도 섞인다. 기존 GT는 plain text라 LaTeX 구조·의미 정답이 없다. 원문 일치/CER만으로 수식 구조 정확도를 판정할 수 없으며 **수식 특화 LoRA 성능을 검증한 것이 아니다**. 입력에 없는 구조 생성·일반 문자 변형·길이 제한을 별도 검토하고 본 라우터에는 연결하지 않았다. 수식 경로 채택에는 고정된 진짜 수식 표본과 구조/LaTeX 정답 또는 사람 검토가 필요하다.

[시각 검토 기록](VISUAL_AUDIT.md)은 고정 crop과 원출력을 대조한 표본 및 화면 QA를 담는다. 수식92호출 모두 예외/길이 제한0이었지만 실행 성공은 구조 정확도를 뜻하지 않는다.

## 유지 범위와 다음 판단

이번 구현은 [service.py](service.py)의 resident callable과 CLI로 재사용할 수 있다. [사용법](USAGE.md). 기존 앱의 기본값·UI·GT·LoRA·검출·crop·정렬 코드는 그대로다. 언어명만으로 모델을 단정하지 않고, 불확실한 입력은 기존 모델로 돌아가게 했다. **{verdict}**

다음 투자가 필요하다면 현재 해로운 전환과 개선 누락 사례를 먼저 확인해야 한다. bbox 분류의 이득 상한은 두 expert의 성능 차이와 oracle 격차로 제한된다. 공식 수식 경로는 별도이며 자동 배포나 같은 데이터의 반복 튜닝을 이어가지 않는다.

실행 중 validation refresh의 결과 저장 위치 오류(NameError)를 발견했다. 이미 저장한 부분 결과·오류를 refresh-storage-failure에 보존하고 test 이전에 수정/해시 재고정 후 sentinel12개를 재확인했다. 모델/GT나 OCR 후보를 바꾸는 재시도는 아니다. 12개 단위/회귀 테스트, resident 출력 parity, frozen weight digest, source/선택 해시, 독립 편집거리, cold 출력·순서 및 viewer 검증 결과는 verification.json/browser-verification.json을 확인한다.
'''
    (ROOT/'REPORT.md').write_text(text)
    save('report-receipt.json',dict(cases=len(cases),formula_cases=len(fc),asset_paths=len(assets),verdict=verdict,new_asset_bytes=sum(p.stat().st_size for p in (ROOT/'assets').iterdir())))
    print(json.dumps(read('report-receipt.json'),ensure_ascii=False))
if __name__=='__main__':main()
