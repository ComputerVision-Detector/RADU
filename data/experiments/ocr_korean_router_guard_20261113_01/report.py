import collections,json,pathlib,re,shutil
from common import ROOT,REPO,OLD,read,save,lines,resource
NAMES=dict(mixed='한글·혼합',fc_a='FC-A',hdbpmn='hdBPMN')
def pct(v):return 'N/A' if v is None else f'{100*v:.2f}%'
def asset(path):
    import hashlib
    p=pathlib.Path(path);name=hashlib.sha256(p.read_bytes()).hexdigest()+p.suffix.lower()
    for old in ['ocr_bbox_router_20261113_01','ocr_radu_mixed_lora_20261113_01','ocr_layout_guard_refinement_20261113_01','ocr_multiline_comparison_20261112_01']:
        if (REPO/'data/experiments'/old/'assets'/name).exists():return '../'+old+'/assets/'+name
    (ROOT/'assets').mkdir(exist_ok=True);shutil.copyfile(p,ROOT/'assets'/name);return 'assets/'+name
def main():
    q=read(ROOT/'quality.json');math=read(ROOT/'math.json');t=read(ROOT/'timing.json');s=read(ROOT/'selection.json');policy=read(ROOT/'diagnostic-policy.json');fit=read(ROOT/'fit-receipt.json');audit=read(ROOT/'audit.json');pages=read(ROOT/'pipeline-smoke.json');md={};stats=[]
    for phase in ['validation','test']:
        rows=['| 평가 층 | 유효/전체 | 고정 parent CER | 현재 라우터 | 보호 후보 | 정확 일치 현재→후보 |','|---|---:|---:|---:|---:|---:|']
        for g,v in q[phase].items():
            scope,domain,tier=g.split('|');m=v['methods'];stats.append(dict(phase=phase,scope=scope,domain=domain,tier=tier,inputs=v['inputs'],valid=v['valid'],methods=dict(parent=m['parent'],diagram=m['current'],router=m['candidate'])))
            if tier=='all':rows.append('| '+scope+' '+NAMES[domain]+' | '+f'{v["valid"]}/{v["inputs"]}'+' | '+' | '.join(pct(m[k]['cer']) for k in ['parent','current','candidate'])+' | '+str(m['current']['exact'])+'→'+str(m['candidate']['exact'])+' |')
        md[phase]='\n'.join(rows)
    cases=[];mathcases=[]
    for phase in ['validation','test']:
        for r in lines(ROOT/(phase+'-case-results.jsonl')):
            c=dict(id=r['key'],gt=r['reference'],phase=phase,scope=r['scope'],domain=r['domain'],texts=dict(parent=r['texts']['parent'],diagram=r['texts']['current'],router=r['texts']['candidate']),
                scores=dict(parent=r['scores']['parent'],diagram=r['scores']['current'],router=r['scores']['candidate']),expert=r['expert_candidate'],expert_current=r['expert_current'],korean_score=r['korean_score'],
                routing_harm=r['candidate_worse'],missed_gain=False,scope_kind=r['scope_kind'],scope_risks=r['scope_risks'],scope_clean=r['scope_clean'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image']))
            cases.append(c)
            if r['scope']=='native' and r['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',r['reference']):mathcases.append(c)
    hot=t['all'];a,b=hot['current'],hot['guard'];p1=sum(r['current_seconds'] for r in pages);p2=sum(r['guard_seconds'] for r in pages)
    summary='한국어 회귀는 test에서 복구됐지만 영문·수식 전사 손실이 남았습니다. 엄격한 validation 채택 기준을 통과하지 못해 운영은 현재 라우터를 유지합니다.'
    viewer_time=dict(hot=dict(all=dict(modes=dict(parent=dict(total_seconds=a['seconds']),router=dict(total_seconds=b['seconds'])),total_ratio=hot['ratio'])))
    (ROOT/'comparison-data.js').write_text('window.RADU_REPORT='+json.dumps(dict(summary=summary,policy=policy,stats=stats,cases=cases,formula=mathcases,timing=viewer_time,names=NAMES),ensure_ascii=False).replace('<','\\u003c')+';\n')
    lang=q['test']['native|mixed|all']['language'];h=lang['Hangul_no_Latin'];mixed=lang['Hangul_including_mixed']
    mt=['| split·진단 | 수 | GT 문자 | 현재 CER | 후보 CER | 현재→후보 exact |','|---|---:|---:|---:|---:|---:|']
    for g,v in math.items():mt.append('| '+g.replace('|',' / ')+' | '+str(v['cases'])+' | '+str(v['chars'])+' | '+pct(v['methods']['current']['cer'])+' | '+pct(v['methods']['candidate']['cer'])+' | '+str(v['methods']['current']['exact'])+'→'+str(v['methods']['candidate']['exact'])+' |')
    mathtext='\n'.join(mt);threshold=policy['threshold'];v=s['diagnostic'];reasons='; '.join(v['reasons'])
    pg=['| 실제 RADU 페이지 | bbox | 현재→후보 wall | 기존/영문 선택 현재→후보 |','|---|---:|---:|---|']
    for p in pages:pg.append('| '+p['kind']+' / '+p['page_id']+' | '+str(p['boxes'])+' | '+f'{p["current_seconds"]:.2f}→{p["guard_seconds"]:.2f}초'+' | '+str(p['current_routes'])+' → '+str(p['guard_routes'])+' |')
    pagetext='\n'.join(pg)
    text=f'''# 한국어 bbox 보호 분류기 개선·비교

2026-11-13 Asia/Seoul. **{summary}**

[전체 14,907개 원본·crop·GT·출력 비교](comparison.html) · [실제 4페이지 RADU 비교](pipeline-comparison.html) · [호출 방법](USAGE.md)

## 고정 범위와 train 활용

기존 한국어 중심 LoRA(parent)와 영문 LoRA(diagram), GT, 검출·crop·읽기 순서, 두 모델의 추론 설정을 고정했다. LoRA optimizer step은 0, GT 수정은 0이다. 공유 앱 코드와 기존 배포·이전 실험은 보존하고 새 실험 디렉터리에서 작업했다.

| 항목 | SHA-256 |
|---|---|
| 기존 LoRA | `{audit['experts_frozen']['parent_sha256']}` |
| 영문 LoRA | `{audit['experts_frozen']['selected_adapter_sha256']}` |
| 새 한국어 분류기 | `{fit['weights_sha256']}` |

160여 장 전체를 학습에 넣지 않았다. 기존 감사 후 남은 train **1,955 crop** 중 한글·Jamo 포함 1,400개를 positive, 한글 없는 555개를 negative로 사용했다. 기존 공개 train의 9,920개 negative(FC-A 1,593, hdBPMN 8,327)를 더해 총 11,875개로 학습했다. 기존 보류 386개는 재도입하지 않았다.

Validation/test를 classifier 학습에서 제외하고 원본 해시와 기존 분할을 대조했다. 전사 원문은 보존하고 한글 포함 여부만 이진 label로 파생했다. 한글·영문 혼합 bbox도 positive다. 이미 살펴본 test를 재평가한 탐색 실험이며, 새 독립 test나 새 필자·template 일반화로 해석하지 않는다.

## 개선한 분류기

RGB를 grayscale ink로 정규화한 뒤 높이 64·폭 256·stride 192 타일로 bbox 전체를 덮는다. 한 bbox의 타일 중 최대 logit으로 학습하는 MIL 방식이므로, 일부 타일을 임의로 한글 정답으로 지정하지 않는다. 작은 CNN(Conv 32/64/96/128, max/mean pooling, linear)을 seed 42, 12 epoch 한 번으로 학습했다. AdamW lr 0.001, weight decay 0.0001, batch 32다.

현재 HOG 라우터가 기존 LoRA를 선택한 bbox는 그대로 둔다. 영문 LoRA로 선택한 bbox 중 CNN 점수가 임계값 이상인 경우만 기존 LoRA로 되돌린다. 런타임 입력은 RGB이며 GT·id·경로·source·OCR 출력 문자열을 분류 특징으로 쓰지 않는다. 분류용 전처리는 OCR crop을 바꾸지 않고 bbox당 OCR은 한 번이다. 타일 범위를 초과해 판단이 불확실한 경우는 기존 LoRA로 보낸다. CNN 점수는 보정된 언어 확률이나 OCR 정답 신뢰도가 아니다.

학습은 classifier {fit['classifier_optimizer_steps']:,} step, bbox 노출 {fit['classifier_bbox_exposures']:,}회다. 학습과 validation 점수 계산에 {fit['seconds']:.2f}초, peak CUDA allocated 약 0.29 GiB를 사용했다. 새 외부 모델·다운로드·패키지 설치·유료 자원은 사용하지 않았다.

## Validation 선택과 미채택 이유

초기 임계값 7개는 한글 GT 2건을 놓쳤다. 새 test 점수·라우팅을 보기 전에, validation에서 현재 영문 경로로 선택된 한글 positive의 최소 CNN 점수 × 0.5를 임계값 후보로 한 번 추가했다. 총 8개를 비교했으며 CNN 재학습·추가 seed·GT 수정은 없었다. 초기 코드와 실패 선택은 `validation-grid-initial/`, `validation-strict-grid/`, 보정 근거는 [CALIBRATION_REVISION.md](CALIBRATION_REVISION.md)에 보존했다.

모든 한글 GT를 기존 LoRA로 보내고, 공개 영문 개선의 90% 이상을 유지하며 각 평가 층 CER 손실과 수식·코드 전사 CER 손실을 각각 0.5%p 이내로 제한하는 조건을 동시에 만족한 정책은 없었다. 개선 유지율은 각 공개 평가 층의 `(parent CER − candidate CER) / (parent CER − current CER)`로 계산했다. 분모가 양수가 아니면 유지율은 N/A로 두고 후보 CER ≤ 현재 CER를 요구했다.

따라서 운영 정책 `guard-policy.json`은 **enabled=False**다. 기본 동작은 현재 두 경로 라우터이며 parent-only로 바꾸지 않았다. 요청한 test 비교를 위해 별도로 고른 **진단 후보**는 validation 5영역 CER 평균이 최소인 임계값 **{threshold:.12f}**다. 엄격한 채택 기준은 통과하지 못했다. 실패 사유는 `{reasons}`다. 코드·가중치·정책을 test 전에 고정했고 test 결과로 임계값이나 모델을 바꾸지 않았다.

{md['validation']}

## Test: 한국어 회귀·영문 성능

{md['test']}

한국어 GT가 있는 native **{mixed['cases']}개 / {mixed['chars']}문자**에서 영문 경로로 보낸 bbox는 **{mixed['current_diagram']}→{mixed['candidate_diagram']}개**로 줄었다. 이 집합의 문자 오류는 {mixed['errors']['current']}→{mixed['errors']['candidate']}개였다. 한글 포함·Latin 문자 없음 집합(native {h['cases']}개 / {h['chars']}문자)은 **{h['errors']['current']}→{h['errors']['candidate']}개**, 고정 기존 LoRA의 {h['errors']['parent']}개로 복구됐다. 이 평가 범위 밖의 한국어 완전 보호를 보장하지 않는다.

영문을 한글로 의심해 기존 LoRA로 되돌리는 오분류가 남아 일부 CER가 올랐다. 모든 오분류를 최종 OCR 점수에 포함했다. 원래 고정 LoRA 대비 영문 개선은 유지했지만 현재 라우터의 영문 성능을 모두 보존하지는 못했다. clean/risk·공백 제외·변경 bbox별 결과는 `quality.json`과 전체 비교 화면에서 확인할 수 있다. `bootstrap.json`의 writer/page 단위 paired bootstrap 5,000회는 탐색적 불확실성 진단이다.

Native 4,851개에는 동일 입력 해시·모델·설정의 고정 expert 출력을 재사용하고 새 분류를 적용했다. 검출 4,550개 / 비어 있지 않은 183페이지는 현재 라우터와 진단 후보를 각각 새로 추론했다. 실제 선택과 출력은 재사용 출력에서 예상한 결과와 4,550개 모두 일치했다. 새 OCR 호출은 9,100회이며 오류·길이 제한 도달은 0회다.

검출 CER의 공통 유효 분모는 **1,208 / 4,550개**, 나머지 **3,342개는 N/A**다. N/A를 한국어 없음이나 분류 정답으로 간주하지 않았다. 이들은 처리 시간·실패·경로 선택 분모에 포함했다. 단어·행·영역·검출 crop을 합쳐 하나의 CER로 만들지 않았다.

## 수식·코드 전사

{mathtext}

정규식은 validation의 수식·코드 전사 유지 기준과 test 유형별 진단에 사용했다. 학습 label이나 런타임 분류 특징으로 쓰지 않았다. 모든 OCR은 동일한 `OCR:` 프롬프트이며 수식 프롬프트나 LaTeX 구조 평가를 추가하지 않았다. `i=0` 관련 test 9개는 전사 성능을 유지했지만 수식·코드 test 218개에서는 소폭 손실이 있었다. 정확한 `until in time` 문구가 있는 현재 native FC-A GT는 0개이므로 N/A다. 예전 OCR 출력만을 근거로 GT를 만들지 않았다.

## 실제 시간

동일 4,550 bbox의 모델 적재 후 실제 요청 시간 합은 현재 **{a['seconds']:.2f}초 → 후보 {b['seconds']:.2f}초**, **{100*(hot['ratio']-1):+.2f}%**다. CNN 전처리·타일·전송·추론 합 {b['CNN_with_preprocessing_transfer_seconds']:.3f}초를 포함한다. CUDA 동기화 후 HOG·adapter 전환·OCR·JSON 쓰기/flush를 측정했고, 독립 adapter 상태 복원 시간은 별도 기록했다. Detector·웹 큐·네트워크 전송은 이 수치에 포함하지 않았다.

{pagetext}

실제 4페이지에서 기존 RADU의 전처리→검출→OCR→Text→관계→저장을 양쪽으로 실행한 시간 합은 **{p1:.2f}→{p2:.2f}초 ({100*(p2/p1-1):+.2f}%)**였다. 프로세스·모델/CNN 적재·I/O 변동이 있는 작은 표본이며 속도 개선으로 일반화하지 않는다. 두 방식의 bbox와 순서, Text 요소 수가 같았다. 전처리 후 전체 page GT 매핑이 없어 page CER는 평가하지 않았다.

새 검출 추론 9,100회의 benchmark wall은 약 381초, peak CUDA allocated 약 1.76 GiB였다. 단계별 자원은 `fit-receipt.json`, `test-scoring-runtime.json`, `benchmark-runtime.json`, `pipeline-smoke/`에 있다. 첫 page worker 실행은 project import 경로 오류로 후보 neural generation 전에 중단됐다. 먼저 실행된 기준선 83개 출력과 오류를 `pipeline-entrypoint-failure/`에 보존하고 entrypoint 회귀 시험 RED→GREEN 후 실행 경로만 수정했다. 이 실패분은 최종 품질·paired 시간 분모에 합치지 않았다.

## 사용·판단

**한국어 회귀 복구 효과는 확인했으나, 영문·수식 보존에 대한 validation 채택 기준을 통과하지 못해 운영 교체하지 않았다.** 기존 배포와 기본 엔진은 그대로다. 새 `radu_guard.recognize_guarded`는 기본적으로 현재 라우터 결과를 반환하고, `diagnostic=True`를 명시하면 이 보고서의 후보를 실행한다. [사용법](USAGE.md)에 동일 RADU 출력 계약을 유지하는 호출 예시가 있다.

다음 개선의 핵심은 짧은 한글·숫자·영문·실제 수식의 시각적 경계를 더 잘 구분하는 분류 표현과 새로운 검증 자료다. 본 test에 맞춘 문자열·파일명 규칙이나 사후 임계값 재선택은 하지 않았다. 후보가 한국어 경로를 보호해도 기존 한국어 LoRA의 원래 문자 오류 415개를 해결한 것은 아니다.

모델·GT·기존 배포 해시, train-only 학습, 원래 순서, 실제 선택·텍스트 일치, 독립 편집 거리 검산은 [verification.json](verification.json)에 있다. 검증된 기존 LoRA를 다시 학습하거나 서비스 재시작·공유 패키지 변경을 하지 않았다.
'''
    (ROOT/'REPORT.md').write_text(text)
    save('report-receipt.json',dict(cases=len(cases),math_cases=len(mathcases),strict_adopted=False,diagnostic_threshold=threshold,summary=summary))
if __name__=='__main__':main()
