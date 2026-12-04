# RADU 고정 LoRA 페이지 감사 재현 — 2026-11-11

현재 근거에서 다음 투자 1순위는 **GT 보완 및 일반 텍스트/CTC 평가 범위 계약 정리**다. apparent FP201을 비텍스트 오탐201로 볼 수 없다. 이번 실행은 이미 존재하던 AI 전수 감사와 추론 캐시를 검증하고 새 경로에서 실제 재생성·재매칭·재채점한 것이다. 새 독립 시각 전수 감사나 사람 검수를 수행했다고 주장하지 않는다. 이미지 표본 1개 contact sheet는 표시 가능성을 확인했다. 독립 사람 검수는 여전히 0건이고 FP13개는 보류다.

## 실행과 고정

적용 가능한 AGENTS.md는 저장소·상위 경로에서 발견되지 않았다. 기존 작업 트리의 .gitignore 수정과 미추적 코드·데이터·실험을 보존했다. HEAD는 b3f65d9163cba05d584d108012edcb19b99b2d37이다. 지정된 종합 기록과 개별 보고서, 기존 페이지 감사·범위 복원·경계 실험 및 실제 구현을 대조했다. 원격 push·라벨 변경·배포·자원 구매·패키지 설치·검출/인식 학습·모델 탐색·threshold sweep은 실행하지 않았다.

선택 모델은 `data/experiments/ocr_v2_vl_lora/train/best-adapter`다. 지정 SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`는 디렉터리 해시가 아닌 **adapter_model.safetensors 파일 해시**이며 현재 일치한다. 공식 base `models/vision_language/PaddleOCR-VL-1.6`, adapter config, processor/tokenizer 및 원본17장/검출397 crop의 파일별 해시는 input-lock.json을 통해 실행 전후 확인했다.

동결 추론 조건은 BF16/SDPA, batch4(잔여 batch 제외), OCR: 프롬프트, left padding, greedy/beams1, max_new_tokens128, min/max pixels112896/200704, max_sequence768이다. 캐시에 기록된 활성 adapter는 default 하나, eval 모드, strict base load이며 tensor/출력 반복이 일치했다. 이번에는 해당 기록과 해시를 검증했고 GPU 반복 실행을 새로 하지 않았다. 신규 추론 입력0·optimizer step0이다. 과거 실행의 C0 138+C1 138+P1 306+반복8=590입력 캐시를 재사용했다.

기존 completion manifest의 423개 산출물 해시를 검사했다. 재생성 결과는 GT 전사·geometry·order·포함 집합·FP ID·주 분류·legacy 지표가 동일했다. 문서 설명 문구만 GT v2 revision 1건과 FP36/47/176 사유3건이 달랐으며 `replay-metadata-differences.json`에 양쪽 원문을 보존했다. 첫 실행은 이 차이로 중단했고 `../ocr_page_audit_replay_20261111/`에 보존했다. 성공한 실행은 이 v2 경로다.

## 1. legacy 재현과 평가 범위

원본 라벨163페이지/3,908bbox, 선택 LoRA crop235는17페이지/16그룹/4,401문자, 오류670 및 CER15.2238%다. 페이지 legacy199는 CTC 조건의 별도 범위이며4,017문자(조립 공백 포함)다. 두 CER 차이를 검출·순서의 기여량으로 해석할 수 없다. 기존17페이지는 반복 사용된 진단 집합이며 독립 test/일반화 성능이 아니다.

legacy 재실행은 TP196/FP201/FN3, P49.3703%/R98.4925%/F165.7718%, 페이지 CER84.7647%, S400/D90/I2915, 역전20을 재현했다. 당시 가능한 매칭 쌍은1,565개다. 수치 불일치는 없었다. FP201 인식문 길이2,637자는 Levenshtein 삽입2,915자와 다른 양이다.

원래 raw 검출500개 중 CTC 평가 범위 ignore가103개를 제거해397개 bank가 만들어졌다. 이번 비교는 요청대로 이397개만 사용한다. 이후 별도 범위 복원 실험은 이미 존재하지만 raw500/GT v3/v4 결과를 이 비교에 섞지 않았다. FN을 그대로 detector 미검출로 단정하지 않는다.

## 2. 페이지 GT와 FP201

GT v2는 일반 텍스트·코드/도식 텍스트·인쇄 머리말/꼬리말을 포함하고, 수식/tensor-only shape/표 숫자/단독 기호/취소선/판독 불확실 영역은 별도 ignore로 남긴 AI 잠정본이다. GT는 모델 출력 정오로 선별하지 않았다는 frozen 판정 기록을 재적용했다. 새 전사를 이번 실행에서 OCR로 만들거나 지식으로 교정하지 않았다. 과거 판정의 독립성 자체를 파일 해시만으로 증명할 수는 없다.

원본17페이지286영역에서 legacy199 중19개 보류, CTC 제외 정상 텍스트32개 복원, 누락 텍스트94개 추가로 포함306개다. ignore/불확실173개를 포함해479레코드다. bbox/text/order/include/type/source links/근거/불확실성/검수 상태는 `audited-gt-v2.json`에 있고 legacy는 별도 보존했다. 전체 변경 추적은 `summary/gt-full-change-trace.json`에 있다. 여러 줄 GT와 분할된 줄·flowchart 순서는 페이지 메모 및 보류에 남겼다.

새94개 geometry는 detector-assisted이므로 독립적인 검출 recall 정답으로 볼 수 없다. 일반 텍스트 전체의 완전성을 사람이 인증한 상태도 아니다. crop M에서는 detector-assisted geometry를 제외했다.

| FP201 주 분류 | 수 |
|---|---:|
| 정상 텍스트 legacy GT 누락 | 94 |
| 수식·기호·표 숫자·취소선 등 제외 영역 | 82 |
| 분할/병합·IoU | 11 |
| 실제 비텍스트 오탐 | 1 |
| 확정 전체 영역 중복 | 0 |
| 판단 보류 | 13 |
| 합계 | 201 |

부분 반복 후보3개는 분할/병합11개에 포함한다. 이웃 줄 유입 보조 태그10개이며 독립 crop 주 원인 확정0개다. confidence는 당시 미저장이라 null이다. `fp201-audit-v2.csv/json`에 ID·bbox·인식문·기존/새 매칭·근거·불확실성·검수 상태가 있다. `review.html`은201개 전체 카드/원본·새 GT overlay를 제공한다. 603개 링크가 모두 실제 파일로 해석되는지 확인했다. 사람 검수 화면을 제공한 사실을 검수 완료로 세지 않았다.

ignore는 예측 면적50% 이상이 단일 ignore bbox에 포함되고 유효 GT와 전혀 교차하지 않을 때 적용한다. 유효 GT와 교차하면 유지한다.93개 제외·mixed26개 유지다. 단일 bbox 기준이며 여러 ignore의 합집합 면적이나 글자 mask가 아니다. legacy 정책과 새 정책을 분리 보존했다.

## 3. 검출·범위 A

| 조건 | 페이지/GT/채점 예측 | 정답 문자 | TP/FP/FN | P/R/F1 % | 페이지 CER % | S/D/I |
|---|---|---:|---|---|---:|---|
| legacy |17/199/397|4,017|196/201/3|49.3703/98.4925/65.7718|84.7647|400/90/2915|
| GT v2, 추가 ignore 없음 |17/306/397|5,695|271/126/35|68.2620/88.5621/77.0982|46.9008|668/428/1575|
| GT v2, ignore 적용 P0 |17/306/304|5,695|271/33/35|89.1447/88.5621/88.8525|30.0615|540/542/630|

기본 매칭은 IoU0.5 maximum-cardinality 일대일이다. 분할/병합 시각 분류 및 >.1 overlap 진단은 기본 TP로 합산하지 않는다. legacy→새 정책 차이는54.7033%p이며 **GT·평가 정책 변경**이다. 모델 개선이나 순수 범위 효과의 인과 기여율이 아니다. FN35 중32는 CTC 제외 정상 텍스트다.

## 4. crop B

동일 M은16페이지/138영역/2,501문자다. IoU≥.5, 양쪽 >.1 이웃 각1개인 유일 대응이며 detector-assisted GT·ignore 교차·분할/병합·불확실 대응을 제외했다. C0/C1 GT 전사·행 ID·batch 멤버/순서는 동일하고 이미지 crop만 바뀐다.

| 지표 | C0 정답 bbox | C1 대응 검출 bbox |
|---|---:|---:|
| micro CER % |13.8745|15.3139|
| 공백 제외 CER % |14.5719|16.0741|
| 완전 일치율 % |23.9130|18.8406|
| S/D/I |240/49/58|263/62/58|
| 오류 |347|383|

검출 crop에서36오류 증가(+1.4394%p),21영역 개선/37악화/80동률이다. 매칭 가능한 영역의 crop/resize 변경 영향이며 누락을 포함한 전체 성능이 아니다. 기존 이미지 사례 검토에는 여백·종횡비·이웃 ink·경계 변화가 있지만 큰 잘림만으로 차이를 모두 설명하지 못했다. 이번에는 사례 인과를 새로 확정하지 않았다.

batch4 크기가 같아도 묶음이 달라진 C1은 기존 cached C1과20/138문자열이 달랐다. 같은 batch 반복은 일치했다. BF16/SDPA 내부 원인은 추정이며 확정하지 않는다. 좋은 batch를 사후 선택하지 않고 B는 paired 캐시만, C는 original 캐시만 사용했다.

## 5. 순서 C와 페이지 D

O0/O1은 같은 M138영역의 original cached 문자열을 변경 없이 조립한다. unmatched·중복 후보·불확실·분할/병합은 제외하므로 전체 페이지 CER이 아니다.16페이지/138영역/2,623문자(구분 공백 포함),813쌍에서 역전1→0, 오류율0.1230%→0%, CER14.3729%→14.2204%다. S257→253, D62/I58은 동일하며4편집 오류 차이다. GT geometry/이미지 순서로 정했으며 문자열 CER 최소화 탐색을 하지 않았다. 흐름도 의미 순서 전체는 여전히 잠정이다.

P0/P1은 같은17페이지/306GT/5,695문자다. P0 CER30.0615%(S540/D542/I630), P1 CER14.1001%(S519/D125/I159), 공백 제외31.2230%→15.0080%다. 페이지 완전 일치는 양쪽0/17이다. P1은 GT bbox+GT 순서의 진단 참조 조건으로 배포 가능한 파이프라인이 아니다.15.9614%p 차이에는 범위·검출·crop·분할·순서·batch가 함께 작용한다. B/C와 더해 원인별 정확한 기여율을 만들지 않는다. P0는 unmatched/누락/불필요 예측을 포함한다. 실패0이며 실패/빈 출력은 테스트에서 삭제로 분모에 남기는지 검증했다.

## 6. 잔여 오류와 다음 투자

P0 잔여 오류는 삽입630·삭제542·치환540으로 한 종류에만 몰리지 않는다. 페이지별 오류 상위는 hf-0137 252/428자, hf-0008 243/341자, hf-0013 202/447자, hf-0094 131/174자다. 상위4페이지가828/1,712오류(48.36%)다. flowchart/코드·누락 범위·불확실 전사/geometry가 겹치며 이 숫자만으로 각 메커니즘을 확정할 수 없다. P1에서도519치환이 남아 인식과 잔여 GT 품질을 함께 검토해야 한다.

우선순위는 (1) 독립 사람의 GT 전사·geometry·완전성 검수와 CTC/VL 범위 계약, (2) crop/분할·병합 및 batch 재현성, (3) 읽기 순서다. 중복 처리와 검출기 학습은 후순위다. 근거는 GT 누락94·CTC 제외 정상32, crop36오류 증가, 순서 공통집합4오류 차이, 확정 전체 중복0·비텍스트1이다. 이 진단17페이지에 맞춘 임계값이나 새 reading-order 모델을 개발하지 않았다. 추가 LoRA 학습을 실행하지 않았다.

독립 사람 검수0, FP13보류, 부분 반복3후보, 의미적 흐름도 순서, 전체 페이지 완전성, detector-assisted GT 편향은 미해결이다. 이후 별도 v3/v4가 일부 GT를 재검토했지만 이번에는 사후 좋은 GT를 골라 score를 바꾸지 않았다. 이 결과는 조건부 진단으로 공유할 수 있으며 인증된 최종 벤치마크로는 준비되지 않았다.

## 검증·재현·파일

현재 실행은16.133초(관련55개 테스트1.982초 포함), 신규 추론0이다. 과거 캐시의 추론41.416초는 이번 실행 시간이 아니다. 전체 프로젝트 테스트 통과를 주장하지 않는다. 별도 구현의 NFC/공백 병합·DP 편집거리·ignore·페이지 조립으로 P0 1,712/5,695를 확인했고 gallery 카드201개와603링크를 확인했다. 결과는 `independent-validation.json`에 있다.

```bash
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_page_audit_replay \
  --output /absolute/path/to/new-run
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_page_audit_verify_replay \
  --root /absolute/path/to/new-run
```

기존 output 경로는 거절한다. 실행 코드 사본은 executed-code/, 입력 hash는 input-lock.json, 추론 조건/환경은 inference-lock.json 및 inference/receipt.json, 캐시 출처는 cache-provenance.json, 실제 테스트는 tests.log, 비교표는 summary/comparisons.csv, 전체 정량은 summary/results.json이다. M.json/M-excluded.json/P1-rows.json은 원래 crop 경로를 유지하고 crop hash를 확인했다. 데이터·대형 모델은 로컬 경로에 남으며 독립 이동 가능한 모델 배포본이 아니다. 최종 파일 해시는 completion-manifest-replay.json에 있다.
