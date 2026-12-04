# 두 고정 LoRA의 bbox 분류·라우팅 검증

2026-11-13 Asia/Seoul. **공개 도식에서 개선했으나 한글·혼합 회귀가 있어 범용 기본값 전환은 보류합니다.** [모든 bbox·원본·crop·GT·OCR 비교](comparison.html). 구현은 이 실험 폴더의 선택형 callable/CLI다. 기존 RADU 웹·검출·crop·읽기 순서·기본 OCR 경로는 수정하지 않았다.

## 고정한 모델과 입력

기존 LoRA SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`, 추가 학습 도식 후보 `76f06a1600f4fa5994de3f029c3fdbc2f12fd5dcfa743537cc4eed72ac31f690`. base·processor·기존 코드와 데이터의 해시는 source-lock/exec-lock/selection-lock에 고정했다. 본 라운드 LoRA optimizer step **0**, GT 수정 **0**. 모델은 base 하나에 두 adapter를 올리고 bbox당 하나만 활성화한다. batch1, OCR:, seed42, greedy, BF16/SDPA, max_new_tokens128, pixels112896/200704, sequence768을 유지했다. adapter 묶음 실행 후 원래 bbox 순서를 복원한다.

train11875 crop만으로 작은 CPU 선형 분류기 두 개를 학습했다. 주 분류기는 도식 출처와 기존 필기 출처의 proxy, 보조 분류기는 train 전사의 한글 포함 여부다. 추론에는 RGB 픽셀만 사용한다. ID·경로·GT·OCR 출력·출처는 특징으로 쓰지 않는다. 이 분류기는 수식/영어/한국어의 완전한 의미 분류기가 아니며 source 스타일 shortcut의 가능성이 있다. 분류 정확도 대신 잘못된 expert 선택까지 포함한 최종 OCR로 평가했다.

validation 첫10정책은 한글-only239→242오류로 실패했다. test 실행 전에 shape-only 한글 보조 head를 추가하고 30개 bounded 정책을 비교했다. 그 결과 source 점수≥0.9, 가로세로비≤12, 한글 의심 점수≤0.2일 때만 추가 LoRA를 선택하도록 고정했다. 그 외에는 기존 LoRA로 돌아간다. 원 점수는 보정된 정답 확률이 아니다. 수정 전 코드·실패 결과도 validation-proxy-only에 보존했다. validation을 통한 설계 탐색이며 test를 보고 기준을 바꾸지 않았다.

원본 파일 해시와 제공된 공개 writer 그룹에서 train/eval 중복0을 재검증했다. 기존 필기 자료의 필자 독립성, 변형·template·사전학습 누수까지 증명하지 않는다. 이 test는 앞선 실험에서 이미 살펴본 탐색 test다.

## OCR 성능

CER는 NFC·공백 연속 정규화 후 문자 편집거리/GT 문자 수다. 공간 단위가 다른 native 행/영역/단어와 검출 crop을 합산한 전체 CER는 만들지 않았다. 아래 모든 오분류·해로운 전환·개선 누락을 포함한다. clean/risk 별 수치·공백 제외 CER·GT-oracle·전체 사례는 paired-analysis.json과 viewer에 있다.

**Validation — 기준 선택에 사용**

| 입력·영역 | 평가 가능 / 전체 | GT 문자 | 기존 CER | 추가 LoRA 고정 | 라우터 CER | 정확 일치 기존→라우터 |
|---|---:|---:|---:|---:|---:|---:|
| native 한글·혼합 | 244 / 244 | 5613 | 13.17% | 13.13% | 13.17% | 53→53 |
| native FC-A | 457 / 457 | 3196 | 30.38% | 16.68% | 19.46% | 177→258 |
| native hdBPMN | 4038 / 4038 | 24533 | 19.27% | 14.11% | 14.49% | 2271→2754 |
| 고정 검출 FC-A | 104 / 182 | 599 | 30.55% | 20.53% | 25.88% | 37→49 |
| 고정 검출 hdBPMN | 88 / 585 | 507 | 21.10% | 15.58% | 15.98% | 45→62 |

**Test — 기준 고정 후 비교**

| 입력·영역 | 평가 가능 / 전체 | GT 문자 | 기존 CER | 추가 LoRA 고정 | 라우터 CER | 정확 일치 기존→라우터 |
|---|---:|---:|---:|---:|---:|---:|
| native 한글·혼합 | 235 / 235 | 4401 | 15.34% | 16.09% | 15.36% | 45→45 |
| native FC-A | 693 / 693 | 4727 | 25.34% | 13.79% | 15.78% | 327→430 |
| native hdBPMN | 3923 / 3923 | 23640 | 18.71% | 13.55% | 13.97% | 2303→2753 |
| 고정 검출 한글·혼합 | 6 / 57 | 74 | 20.27% | 14.86% | 20.27% | 1→1 |
| 고정 검출 FC-A | 566 / 915 | 3329 | 22.95% | 13.97% | 17.21% | 268→306 |
| 고정 검출 hdBPMN | 636 / 3578 | 3982 | 12.93% | 10.10% | 10.62% | 417→451 |

native test4851개는 같은 고정 입력/설정으로 생성한 두 expert 출력의 replay에 새 픽셀 분류를 적용했다. 검출 test4550 bbox/183개 비어 있지 않은 페이지는 기존·라우터를 **실제로 각각 새 추론**했다. 선택하지 않은 expert 출력은 정책 잠금 후 진단용으로만 보충했다. validation은 native4739+검출767이다.

한글-only test 오류는415/2563문자로 동일했다. 한글·혼합 전체의675→676오류는 `hf-0008 / line-4ef06ee1-ee25-4927-b6c9-89145d196095`의 영문 약어 전환 한 곳이다. GT `├ RoPE`, 기존 `- Rope`(3오류), 라우터 `to Role`(4오류)였다. 이는 +0.023%p의 작은 회귀이고 범용 채택의 사전 비회귀 조건은 충족하지 못했다. 이미 test를 본 뒤 이 사례에 맞춰 기준을 고치지 않았다.

검출 test의 문자 CER는 연결/범위가 유효한 **1208 /4550**개만 계산한다. 나머지3342개는 부분·다중·미연결 등의 기존 범위 판정에 따라 N/A이며 실패 수·시간·선택 분모에서 빠지지 않는다. validation 검출은192 /767개, N/A575개다. 빈 검출 페이지와 검출 누락에 대한 page 전체 성능이나 detector precision을 이 평가로 주장하지 않는다. 기존 GT는 수정하지 않았다.

## 잘못된 expert 선택

| test 입력·영역 | 서로 오류수가 다른 bbox | 더 나쁜 expert 선택 | 이득 누락 / 피해 전환 | CER N/A |
|---|---:|---:|---:|---:|
| native / mixed | 81 | 34 | 33 / 1 | 0 |
| native / fc_a | 252 | 56 | 35 / 21 | 0 |
| native / hdbpmn | 1135 | 342 | 76 / 266 | 0 |
| detected / mixed | 1 | 1 | 1 / 0 | 51 |
| detected / fc_a | 184 | 76 | 49 / 27 | 349 |
| detected / hdbpmn | 155 | 62 | 20 / 42 | 2942 |

두 expert의 오류수가 같은 bbox는 선택 오류 분모에서 제외한다. `이득 누락`은 기존 LoRA를 골랐으나 다른 LoRA가 더 나은 경우, `피해 전환`은 추가 LoRA를 골라 기존보다 나빠진 경우다. source-proxy 출처 분류 정확도는 최적 expert 선택 정확도와 다르다. GT-oracle는 배포할 수 없는 진단용 하한이다.

- native|mixed|all: 라우터−기존 CER 95% 구간 +0.00 ~ +0.07%p (17그룹)
- native|fc_a|all: 라우터−기존 CER 95% 구간 -11.97 ~ -6.95%p (7그룹)
- native|hdbpmn|all: 라우터−기존 CER 95% 구간 -6.30 ~ -3.42%p (21그룹)
- detected|mixed|all: 라우터−기존 CER 95% 구간 +0.00 ~ +0.00%p (2그룹)
- detected|fc_a|all: 라우터−기존 CER 95% 구간 -6.90 ~ -4.79%p (7그룹)
- detected|hdbpmn|all: 라우터−기존 CER 95% 구간 -4.23 ~ -1.01%p (21그룹)

공개 데이터는 제공된 writer group, 기존 필기는 원본 페이지 단위로 paired bootstrap5000회를 계산했다. 작은 영역·한글-only의 유의미한 개선이나 새 필자 일반화를 이 구간만으로 보장하지 않는다. 반복 개발에서 쓴 데이터이므로 확증 검정으로 보지 않는다.

## 실제 처리 시간

동일 RTX4090, 4550 bbox/183페이지, 두 방식 모두 warmed resident base. 페이지별 hash로 AB/BA 순서를 정하고 각 방식의 adapter 상태를 따로 유지했다. 짝짓기 때문에 필요한 상태 복원은 timed request 밖이며 별도로 기록했다. 각 요청의 crop 읽기/해시, 픽셀 분류, adapter 전환, OCR, 직렬화·쓰기·flush를 포함한다. detector 자체·웹 큐·전송·페이지 렌더링 시간은 제외다.

- 기존: **182.97초**, bbox당40.21ms, 페이지 중앙값0.887초/p95 2.267초.
- 라우터: **185.52초**, bbox당40.77ms, 페이지 중앙값0.886초/p95 2.242초.
- 전체 요청 합 기준 **+1.40%**, **+2.56초**. 라우터의 분류 합6.11초, 전환 합1.69초. 출력 길이 차이에 따른 generation 시간도 포함하므로 이 차이를 분류기만의 비용으로 보지 않는다.
- 별도6페이지 cold subprocess: 기존 합44.56초(중앙값7.28), 라우터 합45.37초(중앙값7.42). parent는 adapter1개, router는2개를 적재했다. OS 파일 캐시는 지우지 않았다. 모델 적재/보존 검증까지 포함한 process wall이며 웹 서비스의 매 요청 비용이 아니다.

paired 페이지 시간 차이와 영역별 측정, peak CUDA/RAM/PSI는 timing-analysis.json·*-runtime.json에 있다. 실제 호출 총11148회(보존된 저장 오류 시도12회 포함), peak torch allocated 1.76GiB. 유료 자원/설치0. 자원 수치는 이 GPU의 실측이며 다른 GPU에 그대로 적용하지 않는다.

## 수식 경로를 별도로 검증한 결과

공식 [PaddleOCR-VL-1.6 모델 카드](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6#usage)는 `Formula Recognition:`을 지원한다. 이 경로는 두 LoRA를 모두 비활성화한 base로 검증했다. 최대48개를 사전 유형별 hash 선택했으나 실제 가능한 후보는 **46개**였으며 전체 목록·원 출력·crop을 viewer의 수식 탭에서 제공한다. OCR cap128 대 수식 cap512, 동일 낮은 pixel budget이다. prompt와 cap이 함께 달라지는 경로 비교이며 최고 품질 공식 benchmark 재현이 아니다.

| split·후보 유형 | 수 | OCR 원문 일치 | 수식 프롬프트 원문 일치 | 수식 cap/실패 |
|---|---:|---:|---:|---:|
| validation / mixed_candidate | 6 | 0 | 0 | 0/0 |
| validation / operator_code_candidate | 6 | 1 | 0 | 0/0 |
| validation / plain_text_control | 6 | 2 | 0 | 0/0 |
| validation / root_fraction_candidate | 6 | 0 | 0 | 0/0 |
| test / mixed_candidate | 4 | 0 | 0 | 0/0 |
| test / operator_code_candidate | 6 | 0 | 0 | 0/0 |
| test / plain_text_control | 6 | 3 | 0 | 0/0 |
| test / root_fraction_candidate | 6 | 0 | 0 | 0/0 |

root/fraction·operator 후보에는 코드/일반 문구도 섞인다. 기존 GT는 plain text라 LaTeX 구조·의미 정답이 없다. 원문 일치/CER만으로 수식 구조 정확도를 판정할 수 없으며 **수식 특화 LoRA 성능을 검증한 것이 아니다**. 입력에 없는 구조 생성·일반 문자 변형·길이 제한을 별도 검토하고 본 라우터에는 연결하지 않았다. 수식 경로 채택에는 고정된 진짜 수식 표본과 구조/LaTeX 정답 또는 사람 검토가 필요하다.

[시각 검토 기록](VISUAL_AUDIT.md)은 고정 crop과 원출력을 대조한 표본 및 화면 QA를 담는다. 수식92호출 모두 예외/길이 제한0이었지만 실행 성공은 구조 정확도를 뜻하지 않는다.

## 유지 범위와 다음 판단

이번 구현은 [service.py](service.py)의 resident callable과 CLI로 재사용할 수 있다. [사용법](USAGE.md). 기존 앱의 기본값·UI·GT·LoRA·검출·crop·정렬 코드는 그대로다. 언어명만으로 모델을 단정하지 않고, 불확실한 입력은 기존 모델로 돌아가게 했다. **공개 도식에서 개선했으나 한글·혼합 회귀가 있어 범용 기본값 전환은 보류합니다.**

다음 투자가 필요하다면 현재 해로운 전환과 개선 누락 사례를 먼저 확인해야 한다. bbox 분류의 이득 상한은 두 expert의 성능 차이와 oracle 격차로 제한된다. 공식 수식 경로는 별도이며 자동 배포나 같은 데이터의 반복 튜닝을 이어가지 않는다.

실행 중 validation refresh의 결과 저장 위치 오류(NameError)를 발견했다. 이미 저장한 부분 결과·오류를 refresh-storage-failure에 보존하고 test 이전에 수정/해시 재고정 후 sentinel12개를 재확인했다. 모델/GT나 OCR 후보를 바꾸는 재시도는 아니다. 12개 단위/회귀 테스트, resident 출력 parity, frozen weight digest, source/선택 해시, 독립 편집거리, cold 출력·순서 및 viewer 검증 결과는 verification.json/browser-verification.json을 확인한다.
