# HybridOCR 공동 라벨 기반 성능 비교 보고서

상태: 전체 평가 완료 · 146/146장 처리 · 성공 쌍 142장

## 현재 결과에 대한 판단

현재 설정의 Qwen 검수 전면 적용은 권장하지 않는다. 성공 쌍의 micro CER가 증가하고 응답 비용도 늘었다. Paddle 단독을 운영 기준으로 유지하며, Qwen은 선택적 제안 또는 사람 검수 보조로 제한한 뒤 고정 holdout에서 재검증하는 것이 합리적이다.

## 평가 설계

GitHub feat/hybridocr의 커밋 `1fac7f09ed89429b8f209c76e9d6bcadcb84be61`에 있는 hybridocr-references.json의 verified 146개 전체를 선택했다. 데이터셋 총 163장 중 라벨이 없는 17장은 평가에서 제외한다. ID 중복, 비어 있는 정답, 이미지 원본 PNG SHA-256을 검증했다. 정답은 수정하거나 모델 입력에 제공하지 않았다.

두 조건은 PaddleOCR-VL 1.6으로 한 번 추출한 동일 OCR 줄·좌표·순서를 공유한다. Hybrid 조건은 원본 이미지, OCR 및 구조 후보를 Qwen2.5-VL-7B에 보내 ID별 교정문을 적용한다. 새로운 OCR 줄이나 읽기 순서 변경은 허용하지 않는다. 기존 5장 예비실험 수치를 섞지 않고 이번 실행 결과만 집계했다.

## 정량 결과

|지표|PaddleOCR-VL 단독|Paddle + Qwen|
|---|---:|---:|
|문자 오류율 CER (micro)|57.96%|67.83%|
|공백 제외 CER (micro)|61.77%|69.60%|
|어절 오류율 WER (micro)|85.13%|94.24%|
|CER (macro)|64.39%|74.32%|
|WER (macro)|106.53%|112.42%|
|문서 완전 일치율|0.00%|0.00%|
|평균 응답 시간|15.02초|39.31초|
|p95 응답 시간|22.23초|58.20초|

CER 감소량은 -9.87%p, 상대 오류 감소율은 -17.02%다. 쌍별 문서 부트스트랩(10,000회, seed 42)의 micro CER 감소량 95% 구간은 [-16.02, -4.01]%p다. 감소량은 양수일 때 개선이다. 이 구간은 현재 라벨 집합의 변동을 설명하며 외부 문서 일반화나 독립 검증을 보장하지 않는다.

문서별 결과: 개선 69장, 악화 52장, 동일 21장, 두 조건 비교 실패 4장.

OCR 실패 0건, Qwen 실패 4건. 정량 쌍 비교는 두 조건 성공 표본으로 제한하며, 전체 OCR 성공 표본과 Qwen 실패 시 원문 반환 정책은 evaluation.json의 reference_baseline_all_success / reference_hybrid_with_baseline_fallback에서 별도 확인할 수 있다.

### 오류 유형

|유형|Paddle|Hybrid|
|---|---:|---:|
|치환|13384|10405|
|삭제|19982|17403|
|삽입|10242|23224|

삽입 오류 변화는 +12,982자다. 이미지별 출력 길이와 줄 교정을 확인하여 누락 복원, 전사 제외 영역 인식, 기존 줄 중복 추가를 구분해야 한다. hf-0002에서는 교정문 한 줄에 긴 페이지 내용이 들어간 뒤 기존 줄들이 이어져 중복되는 사례가 관찰되었다. 범위 차이만으로 전체 악화를 설명하거나 모든 추가 문자를 환각으로 단정하지 않는다.

Qwen 실패 상세: hf-0022: ValueError: Qwen uncertainties must be a list of strings; hf-0074: ValueError: Qwen output may be truncated; increase HYBRIDOCR_MAX_TOKENS; hf-0104: ValueError: Qwen output may be truncated; increase HYBRIDOCR_MAX_TOKENS; hf-0107: ValueError: Qwen output may be truncated; increase HYBRIDOCR_MAX_TOKENS

전체 146장에 원문 fallback을 적용한 운영 정책 CER: 60.36% → 69.88%. 이 집계도 동일한 146장끼리 비교했다.


### 악화·개선 사례

|표본|Paddle CER|Hybrid CER|CER 감소(%p)|정답 주석|
|---|---:|---:|---:|---|
|hf-0002|83.31%|203.11%|-119.80|메모는 제외하고 진행. 글머리 기호 "•" 사용.|
|hf-0059|49.92%|145.26%|-95.34|주석,메모 확인 필요.|
|hf-0028|43.59%|138.46%|-94.87|수식은 LaTex|
|hf-0057|43.06%|133.57%|-90.51||
|hf-0075|29.94%|118.30%|-88.36|수식은 LaTex|
|hf-0114|241.04%|152.99%|88.06||
|hf-0066|96.91%|25.74%|71.16|수식은 LeTeX. 메모 작성 안함.|
|hf-0023|92.57%|31.19%|61.39|수식은 LaTex|
|hf-0052|83.51%|27.84%|55.67||
|hf-0012|92.54%|37.16%|55.37||

## 해석과 측정 한계

CER/WER는 NFC 정규화, 연속 공백 축약과 앞뒤 공백 제거 후 계산한다. 대소문자·문장부호는 유지한다. 한국어 WER 단위는 공백으로 구분한 어절이다. micro는 오류 수 합/정답 길이 합, macro는 문서별 오류율 평균이다. 오류율은 삽입 때문에 100%를 넘을 수 있으므로 1−CER를 정확도로 표시하지 않는다.

라벨의 notes에는 화살표·포스트잇·괄호 등의 제외와 수식 표기 규칙이 있다. 현재 예측은 전체 페이지이므로 전사 범위 밖의 인식은 삽입 오류로 계산될 수 있다. 읽기 순서 차이도 직렬 문자열의 오류율을 크게 높일 수 있다. 따라서 이 점수는 문자 판독 능력만을 분리한 지표가 아니다. 정답 자체에 검수자 간 합의나 이중 검수 여부가 기록되어 있지 않으며 verified 상태를 신뢰해 사용했다.

응답 시간은 매 요청의 새 프로세스·모델 로딩·종료까지 포함한다. Hybrid 총 시간은 OCR + CPU 구조 후보 생성 + Qwen이다. 상주 모델의 처리량과 혼동하지 않는다. GPU 메모리는 전체 장치 사용량을 0.5초 간격으로 표본 추출하며 바탕화면 등 다른 프로세스를 포함한다. 이번 장비는 RTX 4090 24GB이며 상세 환경과 프롬프트/실행 코드 해시는 evaluation.json에 보존한다.

표 셀·화살표 연결·방향 정확도는 텍스트 전사만으로 측정할 수 없다. 웹의 문자 정렬 강조는 지표와 같은 정규화 문자열의 Levenshtein 최소 편집 경로다. 동률 경로가 여러 개일 수 있으며 강조 위치가 유일한 오류 위치를 뜻하지 않는다. 축소 WebP는 열람용이고 추론은 해시 검증한 원본 PNG로 진행했다.

## 개선 방향 및 검증 계획

1. 평가 기준을 먼저 고정한다. 다수의 정답 notes가 LaTeX 수식을 요구하지만 현재 Qwen 프롬프트는 LaTeX를 금지하고 유니코드 수식을 요구한다. 이 계약 불일치를 우선 해소한다. 제외 영역을 bbox 또는 polygon으로 라벨링하고, 수식·화살표·반복 기호의 전사 규칙과 읽기 순서를 합의한다. 기존 strict 점수를 유지하면서 동일 영역 OCR 평가와 줄 매칭 기반 오류율을 별도 추가한다. 점수를 본 후 정답을 유리하게 정규화하지 않는다.

2. 누락 영역을 복구한다. 현재 Qwen은 기존 OCR ID에만 교정문을 쓸 수 있어 OCR이 찾지 못한 텍스트를 추가할 수 없다. 고해상도 타일 OCR, 방향·원근·조명 보정, 텍스트 영역 검출 재시도를 비교한다. 새 영역은 좌표와 원본 근거를 검증한 뒤 추가한다. 성공 기준은 삭제 오류 감소와 삽입 오류 비증가다.

3. 읽기 순서를 명시적으로 복원한다. 단일 OCR 순서 대신 제목·본문·포스트잇·다단·표를 영역으로 나누고 영역 내 줄 순서와 영역 간 순서를 추정한다. 전역 CER와 줄 단위 CER를 함께 측정해 문자 판독 문제와 순서 문제를 분리한다.

4. Qwen 교정을 선택적으로 적용한다. 페이지 전체가 한 OCR ID의 교정문으로 들어가는 사례를 막기 위해 줄 crop과 해당 줄 ID만 입력하는 실험을 우선한다. 교정문 길이 급증·다른 줄과의 중복을 수락 보류 신호로 사용하고, 수락 임계값은 개발 세트에서 정한다. 저신뢰 줄, 수식·영문 혼합, 의심 문자열을 우선 대상으로 삼는다. 검수 모델의 불확실 표시는 정확도 보장으로 간주하지 않는다. 고정 holdout에서 CER·악화 문서율·지연시간을 함께 검증한다.

5. 출력 안정성과 응답 비용을 낮춘다. JSON 스키마 검증·길이 제한·실패 시 원문 반환을 유지하며, 상주 worker와 요청 큐를 별도 실험한다. RTX 4090에서 두 모델 동시 적재 가능 여부는 메모리 측정 후 결정한다. 모델 로딩 제외 지연시간도 함께 보고한다.

6. 구조는 별도 평가한다. 표 셀 bbox/행·열/병합과 화살표 source/target/direction 정답을 추가하고 셀 텍스트·관계 F1을 측정한다. 규칙 기반 구조 후보는 손글씨·격자·제본선과 혼동할 수 있으므로, 원본 근거와 연결 정확도를 OCR 전사 점수와 별도로 검증한다.

7. 일반화 검증을 분리한다. 페이지 단위 무작위 분할 대신 작성자·노트·인접 페이지 그룹을 기준으로 개발/검증을 분리하고 seed와 ID를 고정한다. 현재 146장 전체 결과는 개발 진단용 기준으로 유지하고, 개선을 확정할 때에는 미사용 holdout에서 사전 정의한 채택 기준을 적용한다.

## 재현

```bash
cd /home/user/Desktop/RADU/HybridOCR
.venv/bin/python -m src.evaluation.ablation score --manifest data/benchmark/shared_labels_20261023/manifest.json --results data/benchmark/shared_labels_20261023/results/results.json --references data/benchmark/shared_labels_20261023/references.json
.venv/bin/python -m src.evaluation.shared_benchmark_report --root data/benchmark/shared_labels_20261023 --destination ../hybridocr-comparison-site/dist
```

정답 출처: https://github.com/ComputerVision-Detector/RADU/blob/1fac7f09ed89429b8f209c76e9d6bcadcb84be61/hybridocr-references.json
정답 파일 SHA-256: `ef3992c809a3cc98536ceed47107dee6c68866c529936dab4862ced3d9a400b9`
입력 manifest SHA-256: `b153e901bf419a97b28d2da580683eed2da2ca3163a97dd6ea983ee0428b609d`

evaluation.json: 정량 집계·문서별 오류 수·원문·환경·해시. comparison.csv: 문서별 지표. sample_scores.json: 최소 편집 오류 수. hybridocr-references.json: 수정하지 않은 제공 정답. 원본 모델 단계별 로그는 로컬 평가 폴더 results/<id>/에 보존한다.
