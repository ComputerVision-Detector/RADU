# 영문·수식 균형 학습 분류기 비교 계획

> **For agentic workers:** superpowers:executing-plans로 격리 폴더에서 실행한다.

**Goal:** 고정 두 LoRA/GT와 한국어 보호를 유지하면서 train의 영문·수식/코드 불균형을 줄이고 validation 선택 후 test에서 현재·직전·새 후보의 OCR/분류/시간을 비교한다.
**Architecture:** 직전 spatial-context CNN과 H64/W256/stride192/max32/MIL max를 그대로 유지한다. 직전 선택 가중치를 초기값으로 쓴다. 한국어/영문/수식·코드라는 train 전사 기반 3개 층에 loss 질량을 배분한다. 런타임은 RGB 기반 한국어 존재 이진 분류와 기존 두 LoRA 경로이며, 수식 OCR 모델이나 세 번째 LoRA를 추가하지 않는다.
**Tech Stack:** 기존 Torch/PIL/NumPy/PEFT/safetensors. 새 환경·설치·다운로드·유료 자원 없음.
**Spec:** 사용자 2026-11-14: 기존 LoRA·GT 고정, 한국어 보호 유지, train 영문/수식·코드 균형 학습, validation 기준 고정 후 현재 라우터·이전 후보와 test 품질/시간 비교.

## 보존과 원인 가설

- 기존 한국어 중심 LoRA SHA ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5, 영문 LoRA SHA 9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05, base·GT·split·검출·crop·순서·추론 설정을 고정한다. LoRA optimizer0/GT수정0.
- Current는 기존 HOG 라우터, previous는 **직전 ocr_korean_router_precision_20261113_01의 epoch8/threshold1.7188157048604304e-06**다. 더 오래된 guard 후보와 혼동하지 않는다. 직전 실험 전체와 공유 앱/환경/배포를 덮어쓰지 않는다.
- Train11875개 중 한국어1400/영문9193/수식·코드1282로 나뉘었다. Negative 영문이 약7.17배 많아 기호 구분 학습이 약해졌을 가능성을 검증한다. 이 가설이 원인으로 입증됐다고 미리 주장하지 않는다. 구조·preprocessing·augmentation·seed·optimizer는 직전 방식에 맞추고 학습 층 균형을 변경한다.

## Train 층 정의·학습

- 기존 감사된 train1955+공개9920=11875만 사용한다. 보류386 및 validation/test를 fit에 넣지 않는다. source/crop 해시 교집합을 확인한다.
- 한글/Jamo 포함은 korean(혼합 포함)으로 우선 분류한다. 나머지에서 sqrt, 연산/비교/괄호류/기호/underscore/backslash/hyphen 또는 if/else/while/for/return/int/float/bool/true/false 단어가 있거나 Latin 문자가 없으면 math_code, 나머지는 english_text다. 정확한 regex와 모든 파생 label을 protocol.py/train-strata.json에 저장한다. 이는 전사 기반 proxy이며 hyphenated word/코드 키워드 등 경계 오분류 가능성을 명시한다. 원본 GT는 수정하지 않는다.
- 직전 모델로 train만 한 번 점수화한다. 직전 threshold 이상인 negative는 hardness4, 짧은(≤8자) 또는 점수≤.2 Korean은 hardness3, 나머지1. 각 **층 내부** hardness 평균을1로 정규화한다.
- Positive weight 평균1, 영문 negative와 수식·코드 negative 각각 총 mass10475/2가 되게 N_negative/(2*N_stratum)를 곱한다. BCE pos_weight10475/1400을 그대로 써서 총 loss 질량을 Korean50%/영문25%/수식코드25%로 맞춘다. 모든 epoch에 모든train을 한 번씩 사용하며 oversampling으로 관측 수를 부풀리지 않는다.
- 직전 공간 CNN 전체 state를 그대로 초기화하고 초기 logit 일치를 확인한다. Seed42/AdamW lr.0003 wd.0001/batch32/24epoch1회, contrast .7–1.3/gamma .8–1.25/blur≤.25. Epoch8/16/24만 validation으로 비교한다. 추가 구조·seed·재시작 탐색은 없다.
- Runtime 특징은 RGB뿐이다. 전사·층 label·source·경로/id·OCR 출력 문자열을 특징으로 쓰지 않는다. 분류 augmentation은 OCR crop을 바꾸지 않는다. 기존 parent 선택을 diagram으로 승격하지 않고 overflow는parent다.

## Validation 선택 — test 전에 고정

- Validation5506개만 checkpoint/threshold 선택에 사용한다. Threshold [.005,.01,.02,.05,.1,.2,.4,.6,.8] 및 현재diagram인 Korean positive 최소 점수의 [.5,.8,1.]배. Inclusive ≥, 0도 비용을 드러내는 후보로 기록한다.
- 한국어 보호: GT한글 포함 bbox 영문 경로0, Korean 오류≤직전/고정parent. Source mixed 전체 오류≤직전/parent, exact≥고정parent는 별도 strict gate다.
- Validation 유효GT/current-diagram에서 math_code 오보호를 직전보다20% 이상 줄이고 english_text 오보호를 늘리지 않는 것을 strict gate로 한다. Native/검출 분모·오보호도 각각 공개한다. N/A는 negative로 보지 않는다.
- 공개 각 native all/clean·검출 CER≤current+.005, parent 대비 current 이득90% 이상 유지; 수식·코드 기존고정regex plainCER≤min(previous, current+.005). 원래 수식 지표 regex(sqrt|[/^=<>])를 변경하지 않아 이전 보고서와 비교 가능하게 한다. 새 학습 층별 지표도 별도로 보여준다.
- 통과 후보 중 math_code 오보호 수→전체 오보호 수→5영역 CER평균→보호수 순으로 선택한다. 통과 없으면 Korean 보호+English 오보호 무회귀 후보를 먼저, 그마저 없으면 Korean 보호 후보를 같은 순서로 진단 선택한다. 모두 실패하면 미충족을 명시한다. 엄격한 기준은 완화하지 않는다.
- Code/weights/policy/inputs/config를 해시로 잠근 뒤에만 새 test 점수/추론을 실행한다. Test 결과에 따른 threshold 변경·재학습·모델 재선택을 하지 않는다.

## Test 비교·시간·산출물

- Native4851개는 입력/설정/두 expert 해시가 같은 고정 출력을 재사용하고 새 분류를 적용한다. 검출4550개/183페이지는 세 방식 모두 새 추론한다(13650 OCR). 페이지별 순서를 순환하고 방식별 adapter 상태를 독립 유지한다. 실제 선택/출력을 cache 예상과 대조한다.
- 검출 GT유효1208/N/A3342 유지. 한국어, 한글포함Latin없음, 영문, 수식/코드, native/검출, clean/risk를 구분한다. 분모와 제외 이유를 공개하고 단어/행/영역 CER를 합치지 않는다. 기존 i=0/until in time 진단을 유지하며 후자는 GT0이면N/A다.
- 해시/decode/HOG/CNN 전처리·전송·추론/adapter전환/OCR/JSON·flush를 포함한 적재 후 시간과 별도 적재·상태복원, GPUpeak/RAM/PSI를 기록한다. Detector/웹큐/네트워크는 별도로 명시한다.
- 실제 고정4페이지×3방식 RADU 연결에서 bbox/순서/Text/관계를 확인한다. Page GT 매핑이 없으므로 page CER를 만들지 않는다. 작은 fullpage 표본의 시간 변동을 속도 개선으로 일반화하지 않는다.
- 전체 원본/crop/GT/세 방식(+고정parent anchor) 비교 HTML, 실제4page 비교, 분류/오류/N/A 전체표, 해시·자원·읽기전용리뷰·로컬묶음을 저장한다. 공유 운영 라우터를 자동 교체하지 않는다.
- 이미 본 test를 재사용한 탐색 비교다. 독립 test/새필자 일반화를 주장하지 않는다. 분류상 올바른 경로와 OCR상 좋은 expert가 다를 수 있음을 구분한다. Plain수식 전사이며 LaTeX 구조 성능은 미검증이다.
- 예상 fit/val1–2분, fresh OCR약10분, fullpage약3분, 분석/검증/저장3–5분. 신경망 전 최신GPU작업/메모리/디스크를 확인한다. 프로젝트8GiB 여유 보호, 새자료는/home/data에 저장하며 타인 작업·공유 패키지·서비스는 변경하지 않는다.

## 구현 단계 / Review Focus

- [ ] protocol/test: train-only 층 정의·질량·Korean 우선·선택 우선순위 RED→GREEN.
- [ ] audit/fit: 직전 전체와 source hash 보존, 동일 구조 초기화, 24epoch1회, 3checkpoint 선택.
- [ ] select/worker: 정책 잠금 후 test score와13650fresh, route/text/원래 순서/adapter 상태 검증.
- [ ] isolated callable/fullpage: 현재 기본값 보존, 실제4page×3, 동일 Text/관계 계약.
- [ ] analyze/report/browser/verify: 층별 오보호·CER·시간·N/A·한계, reviewer, 로컬 묶음 대조.

중점 검토: 학습 층은 GT proxy임을 밝혔는가; 한국어/영문/수식 질량이 실제로50/25/25인가; validation/test가 fit에 섞이지 않는가; previous가 직전 spatial CNN인가; 작은수식/한국어 표본·N/A·추론/I/O 비용을 숨기지 않는가.
