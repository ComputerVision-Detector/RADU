# 한국어 보호 분류기의 영문·수식 오보호 감소 계획

> **For agentic workers:** superpowers:executing-plans 방식으로 이 격리 실험에서 실행한다.

**Goal:** 두 OCR LoRA와 GT를 고정하고 train에서 분류기를 개선한 뒤 validation으로 선택하고 test에서 현재 라우터·이전 보호 후보·새 후보를 비교한다.
**Architecture:** 이전 CNN의 convolution을 초기화로 재사용하고 2×4 spatial average pooling 문맥을 추가한다. 기존 global max/mean logit은 초기화 시 그대로 보존한다. Train에서 이전 모델이 어렵게 본 음성 사례와 짧거나 낮은 점수의 한국어 양성 사례에 가중치를 준다. RGB만으로 기존 영문 경로를 한국어 중심 LoRA로 되돌릴지 결정한다.
**Tech Stack:** 기존 Torch/PIL/NumPy/PEFT/safetensors. 설치·다운로드·유료 자원 없음.
**Spec:** 사용자 2026-11-13의 한국어 보호 유지·영문/수식 오분류 감소·train 개선·validation 선택·test 성능/시간 3자 비교 요청.

## 고정 범위

- 현재 라우터와 이전 실험 ocr_korean_router_guard_20261113_01 전체를 보존한다. 기존 LoRA ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5 및 영문 LoRA 9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05, GT·split·검출·crop·순서·OCR 설정을 변경하지 않는다. LoRA optimizer 0.
- 동일 train 11,875개(기존 라벨링 train 1,955 + 공개 negative 9,920)만 classifier fit에 사용한다. Positive 1,400, negative 10,475. 보류 386개와 validation/test를 fit에 넣지 않는다. 학습 label은 기존 전사에 한글/Jamo 포함 여부이며 혼합도 positive다.
- 이진 분류용 RGB만 런타임 특징으로 사용한다. GT/id/경로/source/OCR 문자열을 사용하지 않는다. 분류 전처리가 OCR crop을 바꾸지 않는다. 타일·MIL·overflow parent 처리는 이전과 같다.

## 원인과 접근 선택

Validation의 이전 보호 후보는 한국어 미보호 0이지만 비한국어 GT를 보호한 사례가 native 171/4578, detected 10/192였다. 짧은 한국어 두 사례 때문에 낮춘 임계값이 영문·수식도 보호한다. Validation RGB에서 실제 짧은 한글과 필기 영문·분수식이 보임을 확인했다. Test의 개별 결과는 학습 가중치나 예외 규칙에 사용하지 않는다.

임계값만 높이는 방법은 한국어 보호를 깨므로 택하지 않았다. 새 외부 언어/OCR 모델 추가는 범위와 비용이 커 택하지 않았다. 기존 작은 CNN에 공간 문맥과 train hard-example 학습을 더하는 방법을 이번 한 라운드로 선택했다. 이 조합의 개별 인과 효과를 주장하지 않는다.

## 학습·선택 프로토콜

- Grayscale H64/W256/stride192, max32 tiles, bbox MIL max. 이전 convolution/global head를 읽기 전용으로 불러오고 context head(128×2×4→1)는 0으로 초기화한다. 초기 출력은 이전 모델과 일치해야 한다.
- 이전 CNN으로 train만 한 번 점수화한다. Negative 점수≥이전 임계값이면 weight4, positive 점수≤.2 또는 전사 길이≤8이면 weight3, 나머지는1. 각 class 내 평균 weight를1로 정규화하고 BCE pos_weight=10475/1400을 사용한다. 이 weight는 validation/test에서 만들지 않는다.
- Seed42, AdamW lr.0003/wd.0001/batch32, 24 epochs 한 번. 대비 .7–1.3, gamma .8–1.25, 약한 blur≤.25만 분류 train 타일에 적용한다. 8/16/24 epoch 3개 checkpoint만 비교하고 재시작·seed/구조 추가 탐색은 하지 않는다.
- Validation 5,506개에만 각 checkpoint를 점수화한다. 임계값은 [.005,.01,.02,.05,.1,.2,.4,.6,.8]와, 현재 영문 경로인 한국어 positive 최소 점수의 [.5,.8,1.]배다. Inclusive ≥ 비교다. 값이0이면 0도 후보이며 무의미한 전부 보호는 비용으로 드러낸다.
- 한국어 보호: validation의 GT 한글 포함 bbox 영문 경로0; native mixed 총 오류·한글 포함 Latin 없음 오류≤고정 parent 및 이전 후보, exact≥고정 parent. 비한국어 GT 오보호는 이전보다20% 이상 감소를 채택 기준으로 한다.
- 공개 native all/clean·검출 각 층 CER≤현재+.005, parent 대비 현재 이득90% 유지, 수식/코드 plain CER≤현재+.005. 분모·N/A와 이득 유지율 정의는 이전과 같다.
- 통과 후보 중 비한국어 오보호 수 최소→5영역 CER 평균→적은 보호 순으로 선택한다. 통과 없으면 한국어 보호 조건을 우선 만족하는 후보 중 같은 순서로 진단용을 선택하고 미채택을 명시한다. 새 후보가 이전보다 낫다고 미리 가정하지 않는다. 운영 앱·기본 엔진은 자동 교체하지 않는다.
- 모델·설정·선택 정책·입력·코드를 test 전에 hash로 잠근다. Test를 보고 threshold/weight/모델을 바꾸지 않는다.

## 비교와 시간

- Current=현재 HOG 라우터, previous=이전 후보의 정확한 임계값 .000693119396727576와 고정 CNN, new=이번 validation 선택 후보.
- Native test 4,851개는 동일 expert 고정 출력을 재사용한다. 검출 4,550개/183페이지는 세 방식 모두 새 추론한다(13,650 OCR 호출). 모델 적재 후 요청·해시·decode·HOG·CNN·adapter전환·생성·I/O 시간, 별도 적재/독립 adapter상태복원, GPU peak/RAM/PSI를 기록한다. 매 페이지 3방식 순서를 순환하고 방식별 adapter상태를 독립 유지한다.
- Test GT 유효 검출 1,208개, N/A 3,342개를 유지한다. 언어별·native/검출별 분모를 분리한다. False protection은 '유효 GT에 한글이 없는데 현재 diagram→parent로 보호'로 정의한다. GT가 이미지 전체 텍스트를 완전히 기술한다고 보장하지 않는 범위는 별도 표시한다.
- 전체 split과 사례별 출력·공통 유효 분모·한국어 오분기·영문/수식 CER·i=0·until in time·plain수식 한계·실측 시간을 보고한다. 이미 본 test의 탐색 재비교이며 독립 일반화 주장을 하지 않는다.
- 기존 실제 RADU 4페이지를 세 방식으로 연결해 동일 bbox·순서·Text/관계 계약을 확인한다. Page GT 매핑이 없으므로 page CER를 만들지 않는다.
- 예상 계산: fit/val 약1–3분, test CNN 약10초, paired OCR 약10분, fullpage 약2분, 분석/검증/저장 약3–5분. 공유 환경·다른 프로세스·예약·유료 자원은 변경하지 않는다. GPU 작업 유무와 프로젝트 여유8GiB를 신경망 시작 전에 확인한다.

## 구현 단계와 검증

- [ ] protocol.py/test_protocol.py: train-only label·가중치, 한국어 보호 우선 선택, 알려지지 않은 범위·disabled fallback. RED→GREEN.
- [ ] guard_net.py/test_guard.py/fit.py: 전체 타일·빈 입력·overflow·MIL, 기존 출력 그대로 초기화, checkpoint/직렬화, train-only fit. RED→GREEN 후 audit·학습·validation 선택.
- [ ] select_policy.py/worker.py: 정책 고정 후 test 점수·13,650회 새 OCR, 원래 순서·고정 expert 출력과 일치·독립 상태 검증.
- [ ] radu_guard.py/page_worker.py: 격리 callable·실제4페이지×3방식, 기본 운영 불변·같은 출력 계약 확인.
- [ ] analyze.py/report.py/verify.py: 전체 결과/언어별/수식/시간·전체 비교 화면·해시 보존·읽기 전용 최종 리뷰·로컬 묶음 검증.

## Review Focus

- Validation/test가 학습 가중치나 예외 규칙에 섞이지 않는가.
- 이전 후보의 모델·정책을 바꾸지 않고 세 방식이 같은 입력/OCR 설정을 사용하는가.
- 낮은 한국어 점수에 맞춘 threshold가 오보호를 얼마나 늘리는지 분모를 모두 보여주는가.
- 올바른 언어 분류와 OCR 개선이 다를 수 있음을 숨기지 않는가.
- N/A·실패·불확실 범위와 실제 I/O·분류 비용·adapter 상태가 성능/시간에서 누락되지 않는가.
