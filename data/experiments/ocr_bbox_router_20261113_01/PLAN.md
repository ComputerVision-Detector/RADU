# Bbox 분류·두 LoRA 라우팅 구현 및 검증

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans task by task.

**Goal:** LoRA·GT·검출/crop/순서를 고정하고 image-only 분류로 bbox마다 한 expert를 선택해 오분류 포함 OCR·실측 시간을 비교한다. 수식 경로는 별도 조사한다.
**Architecture:** 기존 image-only crop에서 작은 특징+선형 분류기를 학습한다. 학습 label은 공개 도식형(domain fc_a/hdbpmn) 후보와 기존 필기형(mixed)의 출처 proxy이며 영어/수식 의미의 완전한 정답이 아니다. 선택 기준은 최종 CER다. base1회+두 adapter 상주, 모델별 묶음 처리 후 원래 순서 복원. 기존 운영 경로는 유지하며 새 독립 모듈만 구현한다.
**Tech Stack:** 기존 PIL/NumPy/scikit-learn CPU, PyTorch/Transformers/PEFT RTX4090; 설치/다운로드 없음.
**Spec:** 2026-11-13 사용자 승인: 두 고정 LoRA bbox 분류/라우팅, validation 기준 선택, 오분류 포함 OCR 및 실제 시간 비교, 수식 별도, 다른 부분 불변.

## Global Constraints

- parent SHA ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5, diagram SHA76f06a1600f4fa5994de3f029c3fdbc2f12fd5dcfa743537cc4eed72ac31f690; base/processor/GT/분할·원본/crop 불변, LoRA optimizer step0.
- main 추론 OCR:, BF16/SDPA, batch1/left padding, 매입력seed42, greedy/beam1, token128, pixels112896/200704. 분류용 resize는 특징에만 쓰고 OCR에는 기존 원 RGB를 넣는다.
- runtime 분류 입력은 crop RGB뿐이다. GT/source/dataset/id/filename/OCR출력은 분류기에 전달하지 않는다. ID는 결과 순서/추적용이다. 낮은 점수는 parent로 fallback한다. raw classifier score를 OCR 정답 확률이라 부르지 않는다.
- 기존 train11875만 분류기 fit. validation/test는 fit에서 제외. 같은 페이지/제공자 필자 그룹의 분리와 원본 해시를 다시 확인한다. 새 source proxy label은 원문 OCR GT를 변경하지 않는다.
- 새 폴더에만 실험 코드/작은 분류기·기록 저장. 공유 환경/드라이버/기존 산출물 삭제/운영 기본값 변경/유료 자원 없음. disk free8GiB 유지, 새256MiB 목표, 기존 이미지와 캐시 최대 재사용.
- 이미 본 탐색 validation/test이다. script/domain classifier 정확도와 실제 expert 선택 오류를 구분한다. 검출 bbox의 부분/다중/미연결 CER는 N/A 유지. 출력 순서·padding·분모 수정 없음.

## Protocol / Files

1. prepare.py: 이전 train11875·native validation4739/test4851과 기존 고정 검출 bbox validation767/test4550을 연결한다. native/검출을 서로 다른 평가 층으로 유지한다. source/crop/code/model 해시 및 재사용 출력 provenance를 기록한다.
2. router.py/test_router.py: PIL+NumPy의 letterbox HOG/밝기·색/기하 특징과 LogisticRegression(C1, balanced, max_iter500, seed42)의 JSON 계수 추론. source proxy 분류기의 한계를 명시한다. RED→GREEN으로 GT 불가/특징 불변/안전 fallback/묶음 후 순서/계수 동일성을 검증한다.
3. validation에서 threshold [.5,.75,.9,.97,.995] × aspect 상한 [12,None]의10개 bounded 정책을 비교한다. parent 고정/B 고정/GT-oracle는 참조다. OCR 출력은 같은 설정·입력 해시가 일치할 때만 재사용하며 부족한 B 검출767개만 생성한다. 신경망 전에 코드·가중치·입력을 잠근다.
4. 채택 후보는 native3domain CER 비회귀/정확 일치 비감소, mixed 한글-only CER 비회귀, 검출 complete_single 각 public domain CER 비회귀, hdBPMN 복수 완전포함 word-presence 비감소, 공개 native 또는 검출에서0.5%p 이상 개선, 선택한 출력의 실패/cap0을 모두 요구한다. 통과 후보 중 native3+검출2domain CER 평균 최소, 동률에는 적은 B 선택. 평균은 선택용이며 전체 CER로 보고하지 않는다. 미통과면 최소 회귀의 진단 정책 하나를 잠그되 운영 채택 없음으로 남긴다.
5. 선택된 정책을 잠근 뒤 test native4851은 분류+고정 expert 출력 replay로 비교한다. 실제 검출 test4550은 A/R 모두 fresh generation한다. source page별 AB/BA 순서를 hash로 정해 paired 측정하며, classifier/crop decode/adapter 전환/OCR/I/O/총 wall/cold load를 구분한다. 모든 bbox는1번 인식, 품질 재시도 없음. 같은 GPU에서 타인 neural 작업이 있으면 새 neural 실행 보류.
6. validation 기준은 test에서 수정하지 않는다. 실제 expert 선택 오류는 GT가능·두 expert 오류수 차이 있는 공통 집합에서 선택한 expert가 더 나쁜 경우로 집계한다. source-proxy confusion/포기율/누락된 개선/피해 오류를 따로 보고한다. GT-oracle는 하한일 뿐 실제 라우터가 아니다. 필요할 때만 미선택 expert의 부족한 검출 출력 보충.
7. 범위별 CER/공백제외/정확 일치/분모/예외와 group bootstrap. latency는 같은 고정 검출 bbox의 처리이며 새로운 검출 실행 자체는 포함하지 않는다.6개 고정 페이지의 별도 subprocess cold A/R도 측정한다. 원래 운영 engine UI는 바꾸지 않고 검증된 모듈과 callable/CLI를 제공한다.
8. 수식: 원본 base의 OCR: 대 Formula Recognition:을 별도 비교한다. native FC-A/기존 필기 GT에서 root/fraction·연산·혼합·일반문자 대조군을 hash로 validation24/test24 최대 선택한다. 이들은 자동 '수식 후보'이며 regex를 수식 정답으로 쓰지 않는다. formula token512, text token128, 다른 설정 동일. LoRA 비활성, 수식 신규 학습 없음. LaTeX와 기존 plain GT의 포맷 차이로 구조 정답률을 주장하지 않는다. 실패/길이 제한/연속 원 출력·원 crop·정성적 검토를 남기고 본 라우터에 합치지 않는다.
9. 실제 출력 재현·계수 parity·모델/GT/원본 hash·독립 CER·브라우저를 검증하고 로컬에 작은 review bundle을 복사한다. 새 실험 모듈의 호출을 문서화한다. 손실/미개선도 보고하고 자동 튜닝을 이어가지 않는다.

## Review Focus

- RGB 외 식별자/GT가 분류기에 새지 않는지, train/eval 그룹 분리인지.
- source proxy의 정답과 expert 선택의 정답을 혼동하지 않는지.
- 다중 adapter resident의 출력이 singleton cache와 같은지, inference freeze와 동시 실행 직렬화가 되는지.
- 그룹 처리 뒤 순서/GT N/A/실패 분모가 보존되는지.
- classifier만 더한 산정이 아니라 실제 decode·전환·generation·load 비용을 재는지.

## Tasks

- [ ] 준비/해시·출력 연결, 분류기 RED→GREEN 구현/fit.
- [ ] validation expert 출력 연결·정책 선택/잠금.
- [ ] actual test A/R·오분류 분석·cold time.
- [ ] 별도 수식 경로 검증.
- [ ] 코드 리뷰/최종 보존·점수·화면 검증/보고서.

## Ledger

Ruling: 공유 체크아웃이 dirty하므로 새 실험 폴더의 독립 callable/CLI로 구현한다. 기존 웹 selector나 app 기본값은 바꾸지 않는다. 범위가 맞지 않으면 실제 웹 통합을 별도 해야 한다는 비용이 있으나 이번 비교에서 다른 부분의 변경을 막는다.
Ruling: 언어만으로 최적 expert를 고를 수 있다는 근거가 없으므로 image-only 도식형 후보 classifier로 시작한다. source 스타일 shortcut 가능성이 있어 source-proxy 정확도만으로 채택하지 않는다.
Review clarification before neural: native primary는 mixed전체/공개clean이며 공개전체도 CER·정확 일치 비회귀를 추가 요구한다. 위험층과N/A를 전체보고/실패분모에서 숨기지 않는다.
Review fixed before neural: per-mode decode/분류/전환/OCR 외 JSON serialize/write/flush 및 request wall도 기록한다. 교대AB/BA가 전환 비용을 오염시키지 않도록 각mode의 독립 logical adapter state를 timed call 밖에서 복원한다. 상태 회귀 테스트 RED→GREEN, 기존 모델 가중치/선택은 바꾸지 않는다.
Validation-only revision: 도식 source proxy만의 첫10정책은 한글-only239→242오류로 기준 미통과했다. test 라우팅 실행 전에 train GT의 한글 포함 여부로 shape-only880특징 선형 head를 추가한다. LoRA/GT/expert 출력·기존 안전 기준은 그대로다. 한글 점수 상한[.01,.05,.2]×기존10의30정책을 validation에서 비교하고 여기서 종료한다. 최초 코드/분류기/10정책/결과는 validation-proxy-only에 보존한다. test 이전의 탐색 수정이며 독립 확증으로 부르지 않는다. 기존767 expert 추론은 재사용하고 새 resident sentinel12개로 binding만 재확인한다.
초기 자원: RTX4090, 타인 neural 작업 없음, free disk9.21GiB. native 기존 출력은 재사용하고 실제 검출 bbox A/R만 새 실행해 대략15–25분의 neural/분석·I/O를 예상하며, 실측으로 갱신한다.
