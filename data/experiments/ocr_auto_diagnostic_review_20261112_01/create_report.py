"""Write evidence notes from measured JSON; does not read or edit model/GT files."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text())
def pct(value):return f'{value*100:.2f}%'
s=read('summary.json');v=read('verification.json');queue=read('review-queue.json')
names={'fc_a':'FC-A (문자 영역)','hdbpmn':'hdBPMN (단어)','mixed':'한글·혼합 (행)'}
score_rows=[];impact_rows=[];coverage_rows=[];category_rows=[];order_rows=[];review_rows=[]
for ds,a in s['aggregates'].items():
    score_rows.append(f"| {names[ds]} | {a['samples']:,} / {a['base']['reference_chars']:,} | {pct(a['base']['cer'])} | {pct(a['lora']['cer'])} | {a['base']['exact']} → {a['lora']['exact']} | {a['exact_gained']} / {a['exact_lost']} |")
for ds,a in s['crop_impact_common_subset'].items():
    impact_rows.append(f"| {names[ds]} | {a['matched_single_GT_cases']:,} / {a['reference_chars']:,} | {pct(a['gt_crop_lora_CER'])} | {pct(a['det_crop_lora_CER'])} | {a['det_crop_worse']} / {a['det_crop_better']} / {a['same_error_count']} |")
for ds,a in s['coverage_by_dataset'].items():
    coverage_rows.append(f"| {names[ds]} | {a['eligible_gt']:,} | {a['detections']:,} | {a['missing_gt']} | {a['unmatched_detections']} | {a['merged_detections']} |")
for cat,a in s['categories'].items():
    category_rows.append(f"| {cat} · {a['label']} | {a['flagged_cases']:,} | {a['selected']} | {a['first_pass']} |")
for a in s['reading_order']:
    order_rows.append(f"| {a['page_id']} | {a['one_to_one_subset']} / {a['stored_gt_order_metrics']['reference_chars']} | {pct(a['stored_gt_order_metrics']['cer'])} | {pct(a['detector_order_metrics']['cer'])} | {a['gt_order_pair_inversions']} |")
questions={
 'A':'입력 crop의 보이는 글자 범위가 GT와 같은가? 두 모델이 같은 답을 냈어도 GT를 자동으로 바꾸지 않는다.',
 'B':'경계에 닿는 성분이 글자인가, 화살표·테두리인가? 실제 잘림이 있는가?',
 'C':'원본 모델의 정답이 LoRA에서 바뀌었는가? 의미 변경과 공백·표기 변경을 구분한다.',
 'D':'변수명·숫자·문자권이 원본과 같은가? 읽기 어려운 원본은 판단 보류한다.',
 'E':'TeX·공백·대소문자 차이인가, 실제 수식/단어의 의미가 바뀌었는가?',
 'F':'GT가 가리키는 글자가 실제로 보이며, 검출 분할 때문에 50% 면적 조건을 놓쳤는가?',
 'G':'여러 단어를 한 행으로 합친 정상 검출인가, 행/노드가 섞였는가? 의도한 읽기 순서는 무엇인가?',
 'H':'보이는 글자가 GT 범위 밖인 것인가, 기호/도형인가, 실제 오탐인가? 미연결만으로 FP 확정 금지.',
 'I':'장황한 출력 감소로 오류 수만 줄었는가? 남은 단어·변수·연산자는 맞는가?',
}
for c in queue:
    if c['tier']==1:
        review_rows.append(f"| {c['review_id']} | {c['review_type']} | `{c['page_id']}` / `{c['region_id']}` | {questions[c['review_type']]} |")
report=f'''# RADU OCR 자동 진단 및 사람 검토 목록

작성일: 2026-11-12, Asia/Seoul. 이번 작업은 기존 저장 출력의 CPU 재분석이다. 새 독립 test 결과가 아니다.

기존 LoRA·원문 GT·RADU 앱을 수정하지 않았다. 추가 모델 호출 0회, optimizer step 0회다. 자동으로 확인 가능한 입력 재현·동일 crop 모델 비교·검출 연결·crop 민감도·읽기 순서 민감도를 계산한 뒤, 사람의 원본 확인이 필요한 질문 {s['review_cases']}개를 9유형으로 추렸다. **먼저 볼 목록은 {s['first_pass_cases']}개**다.

## 바로 보기

- `review.html`: 인터넷·서버 없이 여는 검토 화면. 원본 이미지 원해상도, 위치 표시, 주변 문맥, 실제 입력 crop, 원문 GT, Base·LoRA 출력과 점수를 함께 제공한다.
- `review-queue.csv` / `review-queue.json`: 유형별 최대 6개, 중복 ID·crop 해시 없는 54개 목록. 유형별 우선 2개, 후속 4개다.
- `all-diagnostics.csv` / `.jsonl`: 전체 자동 진단. 경고가 없는 경우도 포함한다. 경고 없음은 GT 정확도 보증이 아니다.
- `summary.json`, `coverage.json`, `common-crop-pairs.json`, `crop-pixel-checks.json`: 재계산 가능한 전체 분모와 대응 정보.
- `PROTOCOL.json`, `input-lock.json`, `verification.json`, `browser-verification.json`: 규칙·해시·보존·화면 검증 증거.

검토 화면의 기본값은 우선 18개다. 페이지·영역 ID·GT·OCR로 검색할 수 있다. 판단과 근거는 브라우저에 임시 저장하고 **검토 의견 JSON 내려받기**로 별도 보관한다. 원문 GT 교체 필드는 없다. 브라우저의 임시 저장이 막히면 탭을 닫기 전에 JSON을 내려받는다. 결과는 모두 미검토로 시작한다.

## 1. 범위와 입력 재현

공개 도식 test 184페이지와 기존 한글·혼합 test 17페이지를 읽었다. GT crop {s['gt_cases']:,}개(FC-A 693 문자 영역, hdBPMN 3,923 단어, 한글·혼합 235행), 저장 검출 crop {s['detector_cases']:,}개(공개 4,493개, 실제 RADU 2페이지 57개)가 대상이다. 동일 페이지에 GT crop과 검출 crop이 함께 있으므로 9,401개를 독립 표본 수로 세지 않는다.

GT crop 4,851개 모두 원본 이미지의 고정 bbox에서 다시 자른 픽셀과 정확히 일치했다. 이는 저장·좌표 재현 확인이며, bbox에 의도한 글자만 들어 있다는 뜻은 아니다. 예를 들어 `hf-0013-line-0019`는 이웃 `line-0018` bbox 면적의 약 49.5%와 겹친다. 모델이 읽은 윗줄 글자가 GT에는 없을 수 있어, 추가 출력 전부를 환각으로 세면 안 된다.

RADU 실제 경로의 두 입력은 기존 전처리를 CPU로 재현했다. 입력 PNG 해시 2개와 실제 검출 crop 57개 해시가 모두 저장된 추론 당시 값과 일치했다. 검출기·OCR 신경망을 다시 호출하지 않았다. 원본 → 전처리 좌표는 저장된 변환 행렬을 사용해 GT에 적용했다.

공개 데이터는 원본 페이지에 검출을 적용했던 실험이며, 현재 RADU 전처리 경로와 다르다. 한글·혼합의 나머지 15페이지에는 저장된 실제 검출 결과가 없어 **검출 미평가**로 남겼다.

## 2. 고정 GT crop의 Base·LoRA 재비교

동일 crop·동일 GT·기존 저장 추론 설정에서 NFC, 공백 묶음/앞뒤 공백만 정규화했다. 대소문자·문장부호는 유지했다. 화면과 CSV의 원문 GT/출력은 수정하지 않았다. 서로 다른 GT 단위를 합친 총 CER는 계산하지 않았다.

| 대상 | crop 수 / 기준 문자 수 | Base CER | LoRA CER | 정확 일치 수 | LoRA로 정답 획득 / 정답 상실 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(score_rows)}

세 집합 모두 문자 CER는 감소했지만, hdBPMN의 정확 일치 단어는 2,336 → 2,303으로 줄었다. 기존 정답 202개가 LoRA에서 틀리고, 오답 169개가 정답이 됐다. 평균 CER 개선만으로 식별자·짧은 단어 사용의 안정성을 보증하지 않는다. 한글·혼합은 113행 개선, 42행 퇴행, 80행 동일 오류 수다.

LoRA의 엄격한 기준 불일치 중 공백·대소문자만 없애면 일치하는 경우는 FC-A 176개, hdBPMN 193개, 한글·혼합 9개다. 이는 표기 민감도 진단이며 공식 점수나 GT를 바꾼 것이 아니다. TeX 표시가 들어 있는 경우도 의미 오류와 별도로 표시했다.

## 3. 검출과 crop 영향

GT 하나가 정확히 하나의 검출에 배정된 **동일 공통 GT 집합**에서, LoRA의 GT crop 출력과 검출 crop 출력을 비교했다. 면적의 50% 이상을 덮는 검출 중 coverage → IoU → 작은 면적 → 고정 인덱스 순으로 선택했다. 미검출·여러 GT 병합·미연결 검출은 이 비교 분모에서 제외했다. 기하학적 연결이 같은 글자 범위라는 보증은 아니므로 의심 사례는 검토 목록에 남겼다.

| 대상 | 공통 GT 수 / 기준 문자 수 | GT crop LoRA CER | 검출 crop LoRA CER | 검출 crop 악화 / 개선 / 동일 |
|---|---:|---:|---:|---:|
{chr(10).join(impact_rows)}

FC-A에서는 입력 crop 변화만으로 CER가 약 5.33%p 나빠졌다. hdBPMN은 약 0.62%p, 한글·혼합 2페이지는 약 1.28%p 차이다. 한글·혼합은 crop뿐 아니라 RADU 전처리도 함께 바뀌므로 crop만의 인과 효과라고 해석하지 않는다. 위 표와 전체 GT crop 표는 분모가 달라 교차 비교하지 않는다.

| 대상 | 검출 평가에 포함된 유효 GT | 검출 수 | 단일 50% 연결 없음 | 유효 GT 미연결 검출 | 다중 GT 연결 검출 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(coverage_rows)}

합계 192개는 **기하학적 미연결 GT 의심**이다. 여러 부분 검출의 합집합은 충분하나 단일 박스가 기준에 못 미칠 수도 있다. 합집합 면적은 중복 면적을 빼고 계산했다. 1,072개 미연결 검출은 확정 FP가 아니다. 공개 1,063개 + 앱 9개이며, GT 범위 밖 글자·보류 기호·도형 등이 섞인다. 과거 FP 201개와 같은 모집단/정의로 확인하지 않았으므로 증감으로 해석하지 않는다.

공개 FC-A 중 14페이지에는 OCR GT가 없다. 이 페이지를 사람이 검수한 `no_text` 음성 GT로 취급하지 않았다. GT가 없으면 CER=N/A다. 여러 native 단어가 하나의 행 검출에 배정된 것은 정상일 수 있으며, 임의 문자열 결합으로 새 GT를 만들지 않았다.

## 4. 읽기 순서 영향의 분리

기존 RADU 2페이지에서 GT와 검출이 1:1로 연결되고 기존 order가 있는 항목만 남겼다. 참조 문자열·항목 집합·개별 LoRA 출력은 고정한 채 직렬화 순서만 바꿨다. 구분 공백까지 포함한 별도 순서 민감도 점수이며, **전체 페이지 CER가 아니다**.

| 페이지 | 공통 항목 수 / 기준 문자 수 | 기존 GT order로 직렬화 | 저장 검출 order로 직렬화 | 전체 연결 집합의 order 역전 쌍 |
|---|---:|---:|---:|---:|
{chr(10).join(order_rows)}

`hf-0013`은 같은 23개 OCR 문자열에서 순서만 바꾸면 65/522 → 130/522 오류로 달라졌다. 현재 y,x 정렬과 기존 GT order 차이가 점수에 영향을 줄 수 있다는 근거다. 다단 배치·삽입 메모에서 **기존 GT order가 의도한 읽기 순서인지 사람의 확인이 필요**하다. 26개 역전 쌍은 전체 연결 항목에서 계산한 보조 진단이며 독립 오류 26건이 아니다. 순서 변경을 RADU 앱에 적용하지 않았다.

## 5. 사람이 볼 목록

| 유형 | 전체 자동 경고 수 (중복 허용) | 선별 | 우선 |
|---|---:|---:|---:|
{chr(10).join(category_rows)}

경고 유형은 서로 겹치며 경계 신호는 도형 선도 많이 잡는다. 전체 {s['flagged_unique_cases']:,}개를 사람이 모두 검토하라는 목록이 아니다. 데이터셋·페이지 다양성을 고려해 유형별 6개를 고르고, 이미 알려진 두 원본 확인 사례를 우선 고정했다. 대표적 실패 질문을 보여주는 목적의 선택이며 비율·오류율 추정을 위한 무작위 표본이 아니다.

| 우선 사례 | 유형 | 페이지 / 영역 | 확인할 질문 |
|---|---|---|---|
{chr(10).join(review_rows)}

`R001`: GT `즉, 일반화 능력을 극대화`와 실제 crop의 윗줄 혼입을 확인한다. `R019`: GT/Base `- Position_ids`가 LoRA에서 `- Position 记录`로 바뀐 사례다. `R013`: Base `evaluate`가 LoRA `introduce`로 바뀐 사례다. 오탈자나 새 GT를 자동으로 만들어 넣지 않았다.

검토 판단은 인식 오류, crop·GT 범위, 검출·분할 문제, 표기 차이, GT·필체 불확실, 경고만 발생, 보류 중 선택하고 보이는 근거를 적는다. 미연결 검출에 대한 판단 역시 별도 의견으로만 남긴다. 추후 GT 정제가 필요하면 이번 원본과 분리한 새 버전과 변경 근거를 만들어야 한다.

## 6. 다음 개선 방향

현재 증거로는 LoRA 추가 학습 전에 **입력 crop 범위와 읽기 순서**를 확인하는 편이 타당하다. 인식 CER 감소와 별개로 검출 crop에서의 악화, 원본 모델의 정답을 잃는 사례, 순서에 의한 점수 변화가 함께 관측됐다.

1. 우선 18개를 확인해 잘못된 인식, crop·GT 범위 불일치, 의도한 읽기 순서를 구분한다. 54개 전부를 미리 검수해야 하는 것은 아니다. 확인이 필요한 유형만 후속 4개씩 확장한다.
2. 잘림·주변 행 혼입이 확인되면 검출 박스/행 분리 및 문맥 범위 후보를 기존 LoRA 고정 상태에서 비교한다. 과도한 padding, 손실 없는 문자 추가, GT 자동 덮어쓰기를 지금 적용하지 않는다.
3. 읽기 순서 문제가 확인되면 단순 y,x 정렬을 문단·열·도식 노드 단위로 묶는 후보를 별도 평가한다. 출력 문자열은 고정해 인식 효과와 순서 효과를 나눠 본다.
4. 식별자·숫자·의미 단어 퇴행은 원본 엔진과 선택형 LoRA를 유지한 채 평가 항목으로 관리한다. test GT를 보고 사례별 엔진을 고르는 식의 배포 규칙은 만들지 않는다.

이 단계에서 모델·GT 수정은 필요하지 않았다. 다만 원본의 모호한 필체, GT가 커버할 글자 범위, 올바른 읽기 순서, GT 밖 검출의 실제 텍스트 여부는 자동 점수만으로 확정할 수 없다. 이 경계에 해당하는 사례를 사람이 확인하도록 분리했다.

## 7. 검증과 보존

- LoRA SHA-256: `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`, 변경 없음.
- 원본 GT·이미지·crop·예측·모델 등 {v['bound_source_files']:,}개 파일 해시 변경 0개.
- 현재 RADU 애플리케이션 {v['application_files_checked']}개 파일의 전후 해시 변경 0개.
- 모델 관련 모듈(torch/paddle/transformers/peft) import 0개, 신경망 호출 0회.
- GT crop 4,851개 원본 픽셀 재현, RADU 입력 2개·검출 crop 57개 byte hash 재현.
- 진단 helper 의미 테스트 9개 통과, 실제 offline Chrome 화면 검증 결과는 `browser-verification.json`에 기록했다.
- 주 진단 빌드 CPU wall time {v['wall_seconds']:.2f}초. 전체 작업자의 분석·자료 작성 시간이나 기존 추론 시간을 포함하지 않는다. 유료 자원을 사용하지 않았다.

원본 이미지·crop은 검토용 사본이며 하드링크가 아니다. 검토 화면에는 원해상도 원본과 SHA가 같은 실제 crop, 별도로 만든 위치/문맥 표시 이미지를 제공한다. 세션이나 기존 웹 앱, 운영 환경을 바꾸지 않았다.

서버 위치: `/home/user/Desktop/RADU/data/experiments/ocr_auto_diagnostic_review_20261112_01`

로컬 위치: `/Users/hyerinkim/Documents/ChatGPT/컴비/data/experiments/ocr_auto_diagnostic_review_20261112_01`
'''
(ROOT/'REPORT.md').write_text(report)
(ROOT/'README.md').write_text('''# OCR 의심 사례 검토 자료

1. 같은 폴더의 `review.html`을 브라우저로 연다. 인터넷·SSH가 없어도 작동한다.
2. 기본 우선 검토 18개에서 원본 위치·주변 문맥·실제 crop·GT·두 OCR 출력을 비교한다.
3. 의심 유형별 후속 사례는 상단에서 선별 목록 전체를 선택해 본다. 총 54개, 유형별 최대 6개다.
4. 판단·근거를 입력한 뒤 검토 의견 JSON을 내려받는다. 원문 GT와 LoRA는 수정되지 않는다.

전체 분석은 `REPORT.md`, 전체 자동 진단은 `all-diagnostics.csv`, 선별 목록은 `review-queue.csv`에 있다. 검토 의견은 원본과 별도로 보관한다. assets 폴더를 HTML과 함께 유지한다.
''')
print('Wrote REPORT.md and README.md')
