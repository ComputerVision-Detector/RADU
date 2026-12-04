# RADU 독립 GT 검수 묶음과 batch 실행 규약 — 2026-11-11

이번 Goal 범위인 **사용 가능한 검수 도구와 batch 진단·추론 실행 규약**을 구현하고 실제 검증했다. 사람의 GT 검수 완료·CER 개선은 완료 조건으로 삼지 않았다. 기존 최초 언어 LoRA와 기존 crop을 유지했고 학습·모델 재선택·crop 개선·임계값 탐색·운영 배포·push·원격 라벨 수정·추가 유료 자원 사용은 없다. Goal 완료 후 새 실험을 자동으로 이어가지 않는다.

## 1. 무엇을 검수해야 하는가

위험 항목의 출처73건(사람 검수37+경계23+FP 보류13)을 원본 ID로 연결해 **고유60항목**으로 정리했다. FP13은37항목의 부분집합이며37과23은 annotation ID가 겹치지 않는다. 연결은 `(image_id, annotation_id)` 또는 저장된 `fp_index`의 명시적 관계만 사용했다. 좌표 유사성으로 병합하지 않았다. 연결 불명확0·ID 누락0이다. 근거와 원본 항목은 `review/risk-items.json`에 보존했다.

권장 순서는 다음과 같다.

1. AI·기존 전사·모델 출력을 숨기고 원본에서 독립 전사한다. FP 보류13을 먼저 보고, 전사/포함 범위37의 나머지와 경계23을 확인한다. bbox는 원본 pixel xyxy다.
2. 각 영역의 전사·bbox·유형·포함/제외 사유·읽기 순서·불확실성을 저장한다. 누락 영역을 추가하고 필요한 분할/병합은 부모/자식과 근거를 남긴다. 지식이나 OCR로 원문을 교정하지 않는다.
3. 일부 위험 항목을 마쳐도 페이지 완전성은 미완료다. **17페이지 전체479레코드**를 확인하고 원본 전체의 빠진 텍스트·머리말·꼬리말·포스트잇·표/수식/취소선/판독 불가를 살핀다. 본문·영문/한글·코드 라벨은 실제 보이는 문자 그대로, inline 수식은 분리 가능하면 별도 영역, 분리 불가능하면 mixed_math와 보류를 남긴다. CTC 사전에 없다는 이유로 정상 텍스트를 제외하지 않는다.
4. 모든 활성 영역 검수와 네 가지 전체 페이지 체크, 검수자·근거·원본 독립 확인을 마친 뒤 페이지 완료를 누른다. 남은 보류·미검수나 포함 영역의 order 동률이 있으면 완료가 거절된다.

`review/GUIDE.md`에 사용 순서와 포함 기준을 상세히 적었다. 검수 화면은 원본 확대·스크롤/가운데 버튼 이동·bbox overlay, 전사/좌표/유형/범위/순서 편집, 추가/분할/병합/보류, 변경 전후 이력, 부분 저장·서버/브라우저 재개·JSON 내보내기/불러오기를 지원한다. 숫자 bbox 입력과 분할/병합 JSON 편집을 사용하며 자동 글자 경계 보정은 없다.

원본 GT 전사·AI 제안·모델 출력은 각각 별도 토글이고 기본 숨김이다. 독립 전사용 text는 기본 빈 문자열이다. 모델 prediction을 text로 복사하는 경로는 없다. 원본/AI 제안은 불변 필드이고 변경 이력에는 before/after·근거·검수자·시각이 남는다. source_version·source_gt_ids·lineage를 보존한다.

## 2. 아직 사람이 검수하지 않은 항목과 페이지

**실제 독립 사람 검수0건**, 위험60항목과 전체479레코드/17페이지 모두 미검수다. 페이지 ID는 hf-0005, hf-0008, hf-0013, hf-0029, hf-0033, hf-0048, hf-0052, hf-0057, hf-0077, hf-0081, hf-0087, hf-0088, hf-0090, hf-0094, hf-0098, hf-0111, hf-0137이다. `review/page-completeness.json`은 전체 페이지 체크 목록이며 기존 GT v4도 독립 사람 인증본으로 바꾸지 않았다.

실제 초안 `review/draft.json`은 revision0/history0, reviewer/reviewed_at=null, human_verified=false다. 실제 입력 없는 human_verified를 만들지 않는다. 검수자·근거·직접 원본 확인 체크가 있는 명시적 확인 동작 뒤에만 설정된다. 신원/독립성은 사용자의 자기 신고이며 외부 인증은 아니다. 수입 JSON도 fingerprint·ID·좌표·원본 불변·검수 이력·페이지 완료 조건을 검사하지만 사람의 실제 판독 사실을 소프트웨어가 독립 증명할 수는 없다.

실제 브라우저 테스트 입력은 `browser-test/`, `browser-final-test/`, `browser-final-fixture/`, `review/test-sessions/`에 TEST로 분리했다. 테스트 영역의 확인 동작도 human_verified=false다. test_mode JSON을 실제 세션에 import하면 거절한다. 실제 sessions/는 비어 있으며 검수 화면을 만든 것을 검수 완료로 집계하지 않았다.

## 3. 보존·실제 환경

저장소와 상위 경로에서 적용할 AGENTS.md는 발견되지 않았다. 최신 종합 기록과 페이지 감사·범위 복원·경계·VL/clean-vision 보고서, 기존 human-review.html/geometry-review.html/review.html 및 실제 평가·데이터·추론 구현을 확인했다. 이전 FP201 감사·raw500 검출 복원·trim 후보 실험은 다시 수행하지 않았다. 기존 Git 수정사항과 미추적 실험을 보존했다. HEAD는 b3f65d9163cba05d584d108012edcb19b99b2d37이다.

고정 adapter는 `data/experiments/ocr_v2_vl_lora/train/best-adapter`이며 SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`는 디렉터리가 아닌 **adapter_model.safetensors 파일 해시**다. 공식 base/processor/tokenizer는 로컬 PaddleOCR-VL-1.6 파일이다. BF16/SDPA, batch4 기존 조건, left padding, OCR:, pixels112896~200704, max_sequence768, greedy/beams1/max_new_tokens128/use_cache=True를 진단 행렬에서 고정했다. eval·활성 default adapter 하나·비학습 상태·strict base load를 실제 확인했다.

RTX4090 24GB / Python3.11.15 / PyTorch2.14.1+cu126 / Transformers5.22.1 / PEFT0.21.2다. 실제 실행 model/processor class는 **설치된 Transformers 구현**이다. 로컬 base 디렉터리의 legacy modeling Python 파일이 직접 실행된다고 가정하지 않았다. 실제 구현 파일과 processor/tokenizer 파일·generation defaults·EOS/PAD·GPU 정보는 `environment.json`에 기록했다.

기존 completion manifest에서 페이지 감사423개·범위 복원591개·경계496개 artifact를 확인했고, base/선택 adapter/processor/crop 등과 합쳐 **고유1,597개 기존 파일**을 `preservation-lock.json`으로 검사했다. 기존 GT v1~v4·예측 bank·선택 기록·원본·검수 화면을 덮어쓰지 않았다. 현재 Goal에서 만든 코드·schema·실행 증거는 새 `data/experiments/ocr_review_batch_20261111/`에 있다.

## 4. batch 차이 재현

출력 확인 전에 `batch/plan.json`을 저장했다. 대상은 기록된13개 변경 영역 전부+기록된 CONV2+validation 목록에서 처음 나오는 미변경 대조군1개, 총15개다. 동반 crop은 구성 문맥 유지용이며 정답/성능을 보고 선택하지 않았다. 원래297/244 목록의 위치를 통해 당시4개 묶음을 복원했다. changed_members의 동반3개는 대상15개를 제외한 원래 validation의 첫3개다.

| 조건 | 대상 실행 | 원래297 대비 문자열 변경 | 대상의 padding 제외 token/이미지 tensor 일치 | 첫 logits hash 일치 |
|---|---:|---:|---:|---:|
| original297 |15|0|15|15|
| 같은 original297 반복 |15|0|15|15|
| compact244 |15|13|15|1|
| singleton |15|8|15|0|
| 같은 singleton 반복 |15|8|15|0|
| batch4 유지·동반 구성원 변경 |15|7|15|1|
| 구성원 유지·순서 반전 |15|0|15|15|

13개 과거 변경 모두 실제 재현됐고, original297/compact244의 대상30출력은 해당 과거 캐시30개와 전부 일치했다. 동일 구성·순서의 반복15쌍과 singleton 반복15쌍은 token뿐 아니라 **전체 생성 score receipt와 input tensor receipt도 일치**했다. 이는 검증한 입력/환경/조건에 한정된다. 모든 batch 구성에서 출력이 같다는 보장은 아니다.

같은 crop의 파일 bytes·디코딩 RGB hash/크기, processor resize tensor·grid·shape/dtype/hash, prompt token IDs·padding 방향·attention mask, 생성 설정·seed·EOS·종료 한도를 기록했다. **같은 대상의 padding을 제거한 입력은105실행 모두 원래 조건과 같았다.** 전체 batch tensor shape/내용은 동반 crop과 padding에 따라 달랐고 이를 별도 기록했다. 외부 캐시를 새 출력으로 섞지 않고 모든 행렬 조건을 실제 실행했다.

CONV2는 모든 고정 **언어 LoRA** 조건에서 `conv2`였다. 과거 `CONV2` 대소문자 차이는 추가 시각 LoRA에서도 보고된 사례이고, 이번 Goal에서 시각 adapter를 활성화하거나 그 결과를 고정 언어 LoRA의 원인으로 혼합하지 않았다. 이번 고정 모델에서 해당 문자열 차이는 재현되지 않았다.

## 5. 차이가 처음 관찰된 단계와 한계

동일 대상 입력인데 logits가 달라져, 사전 고정 대상 순서에서 compact244의 첫 token부터 갈리는 첫 사례 `hf-0106/hf-0106-line-0011`만 추가 계측했다. 원래297/244 두 batch를 사용했고 dtype/backend/가중치/crop/정답은 바꾸지 않았다. 대용량 중간 tensor를 파일로 남기지 않고 대상 slice의 hash·shape·finite·차이 통계만 저장했다.

| 계측 위치 | 동일 여부 / 최대 절대차 |
|---|---|
| 대상 visual embedding |동일 /0|
| 첫 vision layer norm1, Q/K/V, attention out_proj |모두 동일 /0|
| 첫 vision layer norm2 (MLP 입력) |동일 /0|
| **첫 vision layer MLP fc1 출력** |**다름 /0.0625**, RMS0.0029566|
| 같은 MLP fc2 출력 |다름 /0.0625|
| 첫 vision layer 최종 출력 |다름 /0.0625|
| visual 최종 출력 |다름 /28.5, RMS0.0847823|
| 첫 생성 logits |다름 /0.283203125, RMS0.0735915|

대상 fc1 입력과 고정 weight가 같은데 packed 전체 행 크기(2608 대2548)가 달라진 BF16 Linear 계산 출력이 다르다. 따라서 이 사례의 차이는 전처리·padding token 복사·decoder text 처리·외부 캐시보다 앞선 **모델 수치 계산에서 시작**한 근거가 있다. 설치 구현에서 vision attention은 이미지별 chunk로 분리하며, 이 대상의 attention 출력도 동일했다. cross-image attention 오류를 원인이라고 주장할 근거는 없다.

이는 packed shape 의존 BF16 수치 경로라는 진단을 지지한다. 정확한 CUDA/cuBLAS kernel 선택·누산 순서까지 profiler로 입증한 것은 아니다. 특정 라이브러리 결함을 확정하거나 모든13영역이 같은 내부 연산에서 최초 분기한다고 확대하지 않는다. 다른 dtype/backend sweep, 성능 최적화, 모델 수정은 하지 않았다. 변경 행렬의 최초 분기 token 및 각 단계 finite/hash는 `batch/inference/*.json`, `comparisons.json`, `probe-v4/probe-result.json`에 있다. 비유한 생성 score0건이다.

초기 probe는 hook의2차원 packed 출력 전체를 대상으로 잡아 shape가 달랐다. 이는 대상 간 비교에 부적합한 **계측 오류**여서 해당 결과를 보존하고 대상 patch offset slice를 적용한 v2로 수정했다. v3는 attention, v4는 MLP 하위 단계로 계측 범위를 좁혔다. 초기 probe를 모델 출력 오류로 보고하지 않았다. 추론 경로의 기능 결함을 확인해 수정한 것은 아니며 변경은 계측/검증 도구에 한정된다.

실행량은 행렬330입력(대상105+동반225), probe4회×8=32입력(대상8+동반24), 새 규약 CLI smoke2입력으로 **총364 crop 처리**다. 중복된 대표 입력도 실제 처리 횟수에 포함했다. 행렬 단계는 모델 로딩 포함35.615초였다. probe/smoke 전체 로딩 시간은 별도 timer로 측정하지 않아 추정하지 않는다. optimizer step0·추론 실패0이다.

## 6. 이후 공식/LoRA 비교 실행 규약

**RADU-research-singleton-v1**을 선택했다. 하나의 동일 crop을 batch1로 실행하고 각 입력 seed42, BF16/SDPA/left padding/기존 processor/기존 생성 설정을 고정한다. 입력 ID를 정렬하고 파일·픽셀/tensor·모델/설정 해시를 기록하며, 공식 base와 선택 언어 LoRA에 같은 목록을 넣는다. 기준은 재현성과 입력 독립성이다. singleton의 CER을 보고 선택하지 않았고 이번 Goal에서 CER을 새로 비교하지 않았다.

15입력의 단독 반복과 추가2입력 selected CLI 결과가 일치했다. 공식 base의 전체 singleton 비교나 다른 GPU 재현성까지 이번에 검증했다고 주장하지 않는다. 새로운 환경에서는 본 비교 전 사전 선정 입력으로 반복 확인한다. 과거 batch4 캐시·GT가 다른 점수는 별도 버전으로 남기며 직접 개선량을 계산하지 않는다. fixed batch4도 과거 재현용으로 같은 구성원/순서를 유지하면 쓸 수 있지만 새 singleton 결과와 혼합하지 않는다.

실행 CLI는 `src/cv/ocr_research_infer.py`, 규약은 `INFERENCE_CONTRACT.md`다. 같은 GT를 읽더라도 추론에는 원문 전사를 프롬프트로 넣지 않는다. 외부 캐시 자동 재사용이 없고 출력 경로는 새 디렉터리여야 한다. empty/error도 별도 기록하며 이후 채점 분모에서 제외하지 않는다. GT draft가 자동 평가 정답으로 승격되는 기능은 없다.

## 7. 실제 검증

최종 **79개 관련 테스트 통과, 2.154초**다. 새11개는 source73→unique60 연결, source/model/crop/plan drift, partial-save→Store 재시작→export/import, 추가/분할/병합/보류 왕복, 검수자/attestation 없는 human_verified 거부, TEST/실제 혼입 거부, 원본 GT 불변, 부분 영역/페이지 완료 구분, 완전성 체크와 ID/bbox/order 검사, 새 singleton row 정렬/중복/crop drift, 신규 bundle의 미검수/덮어쓰기 거부를 확인한다. 기존68개 OCR 회귀를 함께 실행했다. 전체 프로젝트 discovery는 이번 Goal에서 실행하지 않았으며 과거 환경 의존성 오류를 이 테스트 성과에 섞지 않는다.

기존 설치된 Playwright와 실제 Google Chrome을 사용해 최종 UI를 열었다. 전사 편집→저장→브라우저 종료→다시 실행/재개→JSON 다운로드→import 후 데이터 전체 일치, zoom/scroll, AI 기본 숨김, 실제 추가/분할/병합 버튼과 이력, pageerror0을 확인했다. 최종 실제 사람 작업 화면도 별도로 열어 revision0/17페이지/479영역/모두 미검수·사람 확인0을 확인했다. 증거는 `browser-final-test/browser-receipt.json`, screenshot과 `browser-test/live-unreviewed-check.json`이다. 브라우저 TEST 입력을 실제 검수로 집계하지 않았다.

schema-v2.json은 교환 데이터 형식이고, runtime validator가 fingerprint·원본 필드·ID·bbox·검수 이력·page-completeness를 추가 검사한다. 사람이 JSON 파일을 고의 위조하는 문제를 신원 인증으로 해결하는 도구는 아니다.

## 8. 사람 검수 후 실행할 동일 조건 재평가

이번 Goal 이후 자동 실행하지 않는다. 담당자가 사람 export의 전체17페이지 완전성·모든 활성 영역·미해결 상태·검수자/근거를 확인해 별도 GT 버전/해시로 동결해야 한다. 위험60항목만 검수했다면 부분 검수본으로만 표시한다.

그다음 같은 human GT·같은 원본 crop 생성 규칙·같은17페이지 분모에서 공식 base와 고정 LoRA를 singleton-v1로 비교한다. 인식 전용은 동일 GT bbox, 페이지 파이프라인은 동일 raw500 geometry와 기존 순서(CTC 사전 필터 없음), 동일 include/ignore 정책으로 각각 따로 실행한다. 모델·GT/정답 문자·batch·ignore·정규화·실패 처리를 맞추고 micro/공백 제외 CER·S/D/I·완전 일치·검출 P/R/F1·영역/문자/페이지 분모를 기록한다. 누락·불필요 영역도 전체 페이지 채점에 포함한다. split/merge와 GT geometry 변경의 점수 변화는 모델 개선으로 합산하지 않는다.

batch 규약 변경 전후나 GT v2/v3/v4 대비 변화는 별도 진단으로만 제시하고, 이번에 학습을 추가하거나 모델을 다시 선택하지 않는다.

## 9. 재현과 인계

검수 시작:

```bash
.venv/bin/python -m src.ocr_data.review_bundle --stage serve \
  --root data/experiments/ocr_review_batch_20261111/review --port 8766
# http://127.0.0.1:8766
```

새 경로에서 묶음/행렬 생성·실제 batch 진단:

```bash
.venv/bin/python -m src.ocr_data.review_bundle --stage build --root /new/run/review
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_batch_contract --stage prepare --root /new/run/batch
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_batch_contract --stage infer --root /new/run/batch
# 관찰된 first-token divergence를 같은 두 문맥으로 계측. fresh output 필수.
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_batch_probe --root /new/run/batch --output /new/run/probe
```

최종 회귀:

```bash
.cache/venvs/ocr-vl-lora/bin/python -m unittest \
 tests.test_ocr_review_bundle tests.test_ocr_boundary tests.test_ocr_scope_recovery \
 tests.test_ocr_page_audit tests.test_ocr_clean_vision tests.test_ocr_train_audit \
 tests.test_ocr_lora_round2 tests.test_ocr_vl_lora tests.test_ocr_v2 \
 tests.test_ocr_finetune tests.test_ocr_finetune_page -v
```

생성 경로는 기존 경로를 덮어쓰지 않는다. 단독 CLI 재현 명령은 INFERENCE_CONTRACT.md에 있다. browser-final-test의 실제 자동 검증 스크립트와 모든 실행 소스·schema는 executed-code/에 보존한다. 소스 snapshot은 작업 완료 시점이며, 행렬 실행 후 추가한 config guard와 probe 계측의 버전 차이는 위에 공개했다. 과거 실행 시점 source hash를 사후 생성된 hash로 가장하지 않았다. completion-manifest.json은 최종 코드·보고서·고정 증거의 해시다. 검수 세션/log처럼 이후 사람이 쓰는 mutable 파일은 별도 목록으로 표시한다.

현재 인계 상태는 **사람 검수 대기**다. 실제 사람 검수 완료는 이 Goal의 종료 조건이 아니다. 추가 학습·추가 진단·운영 반영을 자동으로 이어가지 않는다.

브라우저 왕복 검증을 새 테스트 서버/경로에서 재현하려면:

```bash
# 실제 사람 작업 경로와 별도인 fresh fixture를 만든다.
.venv/bin/python -m src.ocr_data.review_bundle --stage build --root /new/browser-fixture
.venv/bin/python -m src.ocr_data.review_bundle --stage serve \
  --root /new/browser-fixture --test-mode --port 8767
# 다른 터미널에서 기존 Playwright 환경을 사용한다. 새 output 필수.
HybridOCR/.venv/bin/python tests/browser_ocr_review_bundle.py \
  --url http://127.0.0.1:8767 --output /new/browser-evidence
```
