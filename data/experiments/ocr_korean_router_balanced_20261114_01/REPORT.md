# 영문·수식 균형 학습 분류기 비교

2026-11-14 Asia/Seoul. **한국어 보호와 test 수식 일부 개선은 확인했지만 validation 기준 미통과와 영문 검출 손실이 남아 기존 운영을 유지합니다.**

[전체 14,907개 원본·crop·GT·출력 비교](comparison.html) · [실제 RADU 4페이지](pipeline-comparison.html) · [호출 방법](USAGE.md)

## 고정 범위와 비교 기준

Current는 기존 HOG 라우터, previous는 **직전 ocr_korean_router_precision_20261113_01의 spatial CNN epoch8**, new는 이번 균형 학습 후보다. 이전 단계의 더 오래된 guard 모델과 혼동하지 않는다. Previous의 임계값은 `1.7188157048604304e-06`이다.

한국어 중심 LoRA `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`, 영문 LoRA `9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05`, GT·split·검출·crop·읽기 순서·OCR 설정을 고정했다. **LoRA 학습 0 step, GT 수정 0**이다. 공유 앱·기본 엔진·이전 결과·가중치·설정은 변경하지 않았다.

## Train 층 균형

감사된 기존 라벨링 train 1,955개와 공개 train 9,920개, 합계 **11,875개**만 classifier 학습에 사용했다. 기존 보류 386개와 validation/test는 넣지 않았다. Train/heldout의 source/crop 해시 교집합을 확인했다.

| 파생 train 층 | 수 | 학습 손실 가중치 합 비율 |
|---|---:|---:|
| 한국어 포함 | 1,400 | 50.00% |
| 영문 text | 9,193 | 25.00% |
| 수식·코드 proxy | 1,282 | 25.00% |

전사에 한글/Jamo가 하나라도 있으면 한국어가 우선이며 혼합도 보호한다. 나머지에서 연산·비교·괄호류·기호, sqrt 및 if/return 등 코드 키워드가 있거나 Latin 문자가 없으면 math_code, 나머지는 english_text로 파생했다. 정확한 regex는 protocol.py/strata-rule.json, 행별 label은 train-strata.json에 있다. **GT를 수정하거나 실제 수식 구조 정답을 새로 만든 것이 아니다.** Hyphenated word나 일반 문장의 코드 키워드도 math_code로 들어갈 수 있는 proxy다.

이전 classifier로 train만 점수화해 어려운 negative에는 hardness4, 짧거나 낮은 점수의 한국어에는 hardness3을 주고 각 층 내부 평균을1로 정규화했다. Negative의 두 층에는 각각 총 mass10475/2, 한국어에는 BCE pos_weight10475/1400을 적용했다. 실제 계수 합이50/25/25인지 검사했다. 이 값은 학습 계수의 합이며 실제 loss나 gradient 기여율을 뜻하지 않는다. 모든 epoch에 모든 train을 한 번씩 사용해 표본 수를 부풀리지 않았다.

## 학습과 Validation 선택

직전 spatial CNN의 **전체 state**를 초기값으로 쓰고 초기 logit 일치를 확인했다. 구조·H64/W256/stride192/max32 tiling·MIL max와 분류용 contrast/gamma/약한 blur는 유지했다. RGB만 런타임 특징이며 GT·층·경로/id·source·OCR 출력 문자열을 쓰지 않는다. OCR crop을 바꾸지 않고 bbox당 OCR은 한 번이다.

Seed42/AdamW lr.0003/wd.0001/batch32/24epoch를 한 번 실행했다. Classifier 8,928 step, bbox 노출285,000회, 학습과 점수 계산 34.27초다. Epoch8/16/24만 validation으로 비교했다. 이는 균형 학습을 포함한 추가 classifier 학습 접근 비교이며 균형화만의 인과 효과를 분리한 실험은 아니다. 새 설치·다운로드·유료 자원은 사용하지 않았다.

선택 checkpoint는 **epoch8**, 임계값 **9.762993024734341e-07**다. 모든 코드·입력·가중치·정책은 새 test 점수 계산 전에 잠갔다. Test 후 모델·threshold·학습 가중치를 바꾸지 않았다.

엄격한 validation 채택은 **False**다. 사유: `math/code false protection reduction <20%; English false protection increased; math/code transcription budget exceeded`. 한국어 보호·오류 무회귀 외에 math_code 오보호20% 이상 감소, 영문 오보호 무회귀, 출처 전체 OCR 무회귀, 공개 영문 이득90% 유지와 각층 CER 손실 .5%p 이내, 고정 수식 전사 CER≤min(previous,current+.005)를 요구했다. 적합 후보가 없으면 한국어 보호와 영문 무회귀를 우선한 진단 후보를 선택하고, 이 조건도 없으면 한국어 보호 후보 중 수식 오보호가 적은 것을 선택한다.

계획의 threshold0 표현은 최소 positive 점수가0인 경우 동적 후보에0도 포함한다는 의미로 사용했다. 이번 최소점수는 양수여서 독립적인0은 비교하지 않았다. 선택은 그대로 보존했다. 0은 전부 보호하는 정책으로, 수식/영문 오보호 제약을 만족하는 후보가 아니다.

| 평가 범위 | 유효/입력 | 현재 CER | 이전 후보 CER | 새 후보 CER | 정확 일치 현재→이전→새 |
|---|---:|---:|---:|---:|---:|
| native / 한글·혼합 출처 | 244/244 | 13.08% | 13.11% | 13.11% | 53→53→53 |
| native / FC-A | 457/457 | 18.65% | 19.12% | 19.12% | 260→261→261 |
| native / hdBPMN | 4038/4038 | 13.95% | 13.97% | 14.05% | 2806→2795→2793 |
| detected / FC-A | 104/182 | 21.04% | 21.37% | 21.37% | 55→54→54 |
| detected / hdBPMN | 88/585 | 16.17% | 14.99% | 14.99% | 63→61→61 |

## Test 분류·OCR 성능

오보호는 유효 GT에 한글이 없고 current diagram인 bbox를 guard가 parent로 되돌린 경우다. Current의 추가 guard 오보호0은 정의상0이며 완전한 언어 분류 정답률이 아니다. GT 범위가 불확실한 N/A를 negative로 간주하지 않았다.

| 범위 | GT proxy 층 | 유효 GT | 현재 diagram 중 유효 GT | 오보호 이전→새 |
|---|---|---:|---:|---:|
| validation / native | english_text | 4202 | 3778 | 110→120 |
| validation / native | math_code | 376 | 295 | 3→3 |
| validation / detected | english_text | 142 | 125 | 10→9 |
| validation / detected | math_code | 50 | 38 | 1→1 |
| test / native | english_text | 4188 | 3852 | 77→80 |
| test / native | math_code | 495 | 413 | 9→8 |
| test / detected | english_text | 965 | 851 | 40→34 |
| test / detected | math_code | 241 | 177 | 4→2 |

| 범위 | 비한국어 GT | 현재 영문 경로 중 비한국어 GT | 오보호 이전→새 |
|---|---:|---:|---:|
| validation / native | 4578 | 4073 | 113→123 |
| validation / detected | 192 | 163 | 11→10 |
| test / native | 4683 | 4265 | 86→88 |
| test / detected | 1206 | 1028 | 44→36 |

한국어 GT native **168개 / 3408문자**의 영문 경로 수는 현재/이전/새 **3 / 0 / 0개**, 문자 오류는 **525 / 522 / 522개**다. 한글 포함·Latin 없음 집합 131개 / 2563문자의 오류는 **418 / 415 / 415개**다. 검출 한국어 GT는 validation0/test2개24문자뿐이므로 일반화 근거가 작다.

| 평가 범위 | 유효/입력 | 현재 CER | 이전 후보 CER | 새 후보 CER | 정확 일치 현재→이전→새 |
|---|---:|---:|---:|---:|---:|
| native / 한글·혼합 출처 | 235/235 | 15.43% | 15.31% | 15.31% | 44→45→45 |
| native / FC-A | 693/693 | 14.77% | 14.87% | 14.83% | 445→445→445 |
| native / hdBPMN | 3923/3923 | 13.25% | 13.36% | 13.36% | 2803→2797→2794 |
| detected / 한글·혼합 출처 | 6/57 | 20.27% | 20.27% | 20.27% | 1→1→1 |
| detected / FC-A | 566/915 | 14.69% | 14.90% | 14.69% | 331→329→330 |
| detected / hdBPMN | 636/3578 | 10.12% | 10.30% | 10.40% | 457→453→451 |

Native4,851개는 동일 입력/설정/고정 expert 출력을 재사용하고 새 분류를 적용했다. 검출4,550개/183페이지는 세 방식 모두 새 추론했다(**13,650 OCR**). 실제 route/text가 방식별4,550개 모두 고정 cache 예상과 일치했다. 검출 CER 유효 분모는1,208/4,550이고3,342개는N/A다. N/A는 호출·시간 분모에 포함했다. 단어/행/영역 CER를 합쳐 하나의 점수로 만들지 않았다. 분류상 올바른 경로가 항상 더 좋은 OCR expert를 뜻하지는 않는다.

## 고정 수식·코드 전사 진단

| 범위 | 수/GT 문자 | 현재 CER | 이전 후보 CER | 새 후보 CER | 정확 일치 현재→이전→새 | 오보호 이전→새 |
|---|---:|---:|---:|---:|---:|---:|
| validation / formula_or_code | 147/1376 | 26.02% | 27.18% | 27.18% | 60→60→60 | 1→1 |
| validation / i_zero | 5/85 | 18.82% | 18.82% | 18.82% | 2→2→2 | 0→0 |
| validation / until_in_time | 0/0 | N/A | N/A | N/A | 0→0→0 | 0→0 |
| test / formula_or_code | 218/1942 | 22.45% | 22.76% | 22.61% | 108→108→108 | 5→4 |
| test / i_zero | 9/129 | 8.53% | 8.53% | 8.53% | 5→5→5 | 0→0 |
| test / until_in_time | 0/0 | N/A | N/A | N/A | 0→0→0 | 0→0 |

이 표의 regex(sqrt|[/^=<>])는 이전 실험부터 고정한 지표로 바꾸지 않았다. 새 학습 math_code proxy와 같은 집합이라고 표현하지 않는다. 동일 `OCR:` 프롬프트이며 LaTeX 구조 정확도는 평가하지 않았다. until in time 정확 문구의 현재 native FC-A GT는0이므로N/A다. 예전 출력으로 GT를 만들지 않았다.

## 실제 시간과 RADU 연결

동일4,550bbox의 적재 후 요청 합은 **현재 188.25초 / 이전 189.28초 / 새 188.84초**다. 새 후보는 현재 대비 **+0.32%**, 직전 대비 **-0.23%**다. 과거 run의 시간을 가져와 직접 비교하지 않고 세 방식 모두 이번에 재측정했다.

해시·decode·HOG·CNN 전처리/전송/추론·adapter전환·OCR·JSON쓰기/flush를 포함하고 CUDA를 동기화했다. 페이지별 순서를 순환하고 방식별 adapter상태를 독립 유지했다. 적재와 측정 밖 상태복원은 별도 기록했다. Detector·웹큐·네트워크는 이 hot 시간에서 제외했다.

| 실제 RADU 페이지 | bbox | 현재/이전/새 시간(초) |
|---|---:|---:|
| korean / hf-0137 | 83 | 19.47 / 20.47 / 19.47 |
| english_diagram / hdbpmn:ex07_writer0088 | 20 | 15.39 / 13.79 / 13.74 |
| math_text / fc_a:writer21_14 | 20 | 10.06 / 10.30 / 10.20 |
| code_i_zero / fc_a:writer6_7b | 14 | 10.04 / 10.03 / 11.07 |

실제4페이지 전처리→검출→OCR→Text→관계→저장 합은 현재/이전/새 **54.97 / 54.58 / 54.48초**다. 진단 page worker는 두CNN을 함께 적재하며 작은 표본의 적재·I/O 변동을 속도 개선으로 일반화하지 않는다. 같은bbox·원래 순서·Text 요소 수를 확인했다. Page GT 매핑이 없어 page CER를 만들지 않았다.

## 판단과 보존

Validation에서 수식·코드 오보호는4→4, 영문은120→129로 채택 기준을 통과하지 못했다. **운영 라우터는 유지하고 새 후보는 진단용으로 보존한다.** Test에서 일부 개선이 보이더라도 validation 실패를 test로 뒤집어 채택하지 않는다. 새 classifier의 한국어 보호는 기존 LoRA의 원래 한국어 인식 오류를 해결한 것과 별개다.

Test 수식·코드 proxy 오보호는 native9→8개, detected4→2개로 줄었다. 고정 수식·코드218개 전사 CER도 직전22.76→22.61%로 낮아졌지만 current22.45%보다 높다. 검출 FC-A는14.90→14.69%로 current 수준을 회복했고, 검출 hdBPMN은10.30→10.40%로 악화됐다. 영문 proxy 오보호는 native77→80개, detected40→34개다. 이처럼 언어 오보호 감소와 최종 OCR 개선은 항상 함께 움직이지 않았다.

균형 학습만으로 한국어 보호·수식 오보호·영문 OCR을 동시에 만족하는 기준을 얻지는 못했다. 동일 test에 맞춘 추가 반복 대신, 다음 투자에는 언어 label과 실제 expert 오류 차이를 구분하는 라우팅 목표 및 새 독립 검증 자료가 필요한지 검토해야 한다. 이는 후속 가설이며 효과를 검증한 것은 아니다.

이미 본 test를 다시 평가한 탐색 비교다. 독립 test·새 필자·새 template 일반화나 전체 page 정확도라고 표현하지 않는다. 전체 clean/risk·공백 제외·층별 분모는 quality.json, writer/page bootstrap은 bootstrap.json, 자원은 fit/benchmark/test-scoring receipt에 있다. 원본·모델·기존 배포·순서·fresh parity 검증은 [verification.json](verification.json), 실행 방법은 [USAGE.md](USAGE.md)에 있다.

처음 준비 단계에서 새 파생 metadata를 이전 실험에 기대한 copy 경로 오류가 있었다. NN 학습 전에 중단됐고 test_audit RED→GREEN으로 준비 코드만 고쳤다. 실패 로그는 audit-initial-failure.log와 audit-test-red.log에 보존했다. 이후 fit은 한 번만 실행했다. 추가 tuning을 자동으로 이어가지 않는다.
