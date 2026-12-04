# RADU 웹 자동 모드에서 쓰는 튜닝 모델 — 2026-11-18

웹에서 OCR 처리 모드를 "자동 모드 · 혼합 문서"(`paddleocrvl16routed`)로 두면 **직접 튜닝한 모델 3개가 모두 실행된다**. 세 모델 모두 공개 다국어 기반 모델에 우리가 학습한 LoRA adapter를 붙인 것이다. 한국어 전용 기반 모델은 쓰지 않는다.

## 모델 3개

| # | 모델 | 기반 | 설정 | 학습 자료 | 자동 모드에서 하는 일 | 경로 |
|---|---|---|---|---|---|---|
| 1 | 한국어 필기 LoRA | PaddleOCR-VL 1.6 | r8 / α16 | 직접 라벨링한 노트 train 129쪽, epoch 3 선택 (validation CER 14.2%) | 글자 영역의 기본 인식 경로 | `data/experiments/ocr_v2_vl_lora/train/best-adapter` |
| 2 | 영문·도식 글자 LoRA | PaddleOCR-VL 1.6 | r8 / α16 | 공개 데이터 전사 9,920개, epoch 2 | 라우터가 영문·도식 글자로 판단한 영역 인식 | `data/experiments/ocr_radu_dual_route_20261113_01/epoch-2-adapter` |
| 3 | Qwen3-VL 구조 LoRA | Qwen3-VL-4B-Instruct | r16 / α32 | 16개 source | 도식(도형·화살표·연결)·수식(LaTeX)·표(셀) 구조 인식 | `models/radu/qwen3-vl-4b-lora-final/` |

### 모델 풀네임

세 모델 모두 따로 정한 공식 이름은 없다. 아래는 기반 모델의 공식 이름과 코드에서 쓰는 이름이다. 기반 모델 이름은 각 adapter의 `adapter_config.json`(`base_model_name_or_path`)과 로컬 모델 README 기준이다.

| # | 기반 모델 공식 이름 | 우리 LoRA | 코드에서 쓰는 이름 |
|---|---|---|---|
| 1 | `PaddlePaddle/PaddleOCR-VL-1.6` (로컬 `models/vision_language/PaddleOCR-VL-1.6`) | `ocr_v2_vl_lora/train/best-adapter` | 라우팅 안의 adapter 이름 `parent`, 한국어 전용 모드 엔진 `paddleocrvl16lora` |
| 2 | `PaddlePaddle/PaddleOCR-VL-1.6` (1번과 같은 기반 모델) | `ocr_radu_dual_route_20261113_01/epoch-2-adapter` | adapter 이름 `diagram`. 1번과 합친 자동 모드 엔진은 `paddleocrvl16routed`, 결과에는 `PaddleOCR-VL-1.6 + bbox-routed LoRA`로 기록 |
| 3 | `Qwen/Qwen3-VL-4B-Instruct` | `qwen3-vl-4b-lora-final` (`checkpoint-6000`, `checkpoint-18000`) | 엔진 `qwen3vl-lora`, 설정 `configs/qwen3_vl_4b_lora_final.json`, 잠금 `configs/structure_qwen_lora.lock.json` |

글자 영역 검출에 쓰는 `PP-OCRv6_medium_det`는 튜닝하지 않은 기존 모델이라 이 목록에 넣지 않았다.

3번은 한 번 학습한 결과에서 체크포인트 두 개를 쓴다. 도식은 `checkpoint-6000`을 쓰고, 수식·표는 `checkpoint-18000`을 쓴다(19,347 step에서 중단한 학습 중 선택). 웹 사이드바의 "연결된 LoRA 모델 4개"는 이 두 체크포인트를 따로 센 숫자다.

## 실행 흐름

`src/web/backend/app.py`의 `_analyze()` 기준이다. 요청마다 별도 worker 프로세스에서 실행된다.

1. **전처리**: `src/cv/preprocess.py`가 원근, 회전, 밝기 순서로 보정한다. 아래 단계는 모두 보정된 이미지를 쓴다.
2. **구조 인식 (3번, 먼저 실행)**: `src/cv/structure_qwen.py`가 도식 → 수식 → 표 순서로 3번 LoRA를 실행해 도형·화살표·관계, 수식 LaTeX, 표 셀을 얻는다. 실패하면 OpenCV 후보 검출로 대체하고 `structure_unavailable` 경고를 남긴다.
3. **OCR (1·2번)**: `src/cv/ocr_dual_route.py`와 `ocr_dual_route_worker.py`가 담당한다.
   - PP-OCRv6_medium_det(튜닝하지 않은 기존 검출기)가 글자 영역을 찾고, 영역마다 잘라 낸다.
   - PaddleOCR-VL 1.6 기반 모델을 한 번 올리고, 1번(`parent`)과 2번(`diagram`) adapter를 함께 올려 둔다.
   - 잘라 낸 영역마다 가벼운 이미지 분류기(HOG 등 이미지 특징 + 로지스틱 회귀, `router.py`/`classifier.json`)로 "영문·도식 점수"와 "한글 점수"를 계산한다.
   - 영문·도식 점수가 0.5 이상이고, 가로세로 비가 12 이하이고, 한글 점수가 0.2 이하인 영역만 2번으로 보낸다. 나머지는 모두 1번으로 보낸다(`policy.json`). 같은 adapter로 가는 영역끼리 묶고 adapter를 바꿔 가며 읽는다.
   - OCR이 실패해도 분석 전체가 멈추지는 않고 `ocr_unavailable` 경고를 남긴다.
4. **합치기·관계 분석**: OCR 줄은 `Text` 요소로 추가되고 내용은 바꾸지 않는다. `relate()`가 위치를 보고 글자를 도형·셀에 붙이고, Qwen이 화살표의 시작·끝 노드를 준 경우 그 값을 그대로 쓴다. 나머지 관계는 기하 추론으로 정한다.
5. **저장**: 결과 JSON을 세션 폴더에 저장하고 편집기에 띄운다.

API로 부르면 다음과 같다.

```text
POST /api/analyze?ocr_engine=paddleocrvl16routed&device=gpu:0&structure=qwen-all
```

## 자동으로 Qwen이 켜지는 방식

- `src/web/frontend/app.js`의 `syncStructureDefault()`는 OCR 모드가 `paddleocrvl16routed`이면 구조 인식 모델을 `qwen-all`로 바꾸고, 다른 모드이면 `opencv`로 바꾼다.
- 사용자가 "구조 인식 모델"을 직접 바꾸면(`structureChosen = true`) 그 선택이 우선한다. 이후 OCR 모드를 바꿔도 다시 덮어쓰지 않는다.
- `src/web/frontend/index.html`의 구조 인식 기본 선택도 `qwen-all`이다.
- 선택값은 백엔드에서 `RADU_STRUCTURE_MODEL` 환경변수로 analysis worker에 전달된다(`src/web/backend/app.py`). 고정된 `analysis_worker.py`를 고치지 않으려고 이렇게 했다.

이미지 하나를 처리할 때 1·2번은 영역 단위로 실행되고, 3번은 페이지 단위로 실행된다.

## 모두 실행되는 조건과 예외

- **GPU 0이 필요하다.** CPU를 고르면 두 경로 OCR과 Qwen 모두 거부된다(400).
- **2번 LoRA는 해당하는 영역이 있을 때만 호출된다.** 한글만 있는 페이지에서는 모든 영역이 1번으로 갈 수 있다. 실제 분배 결과는 `ocr.metadata.route_counts`(`parent` = 1번, `diagram` = 2번)에서 확인한다.
- **Qwen 실행이 실패하면** OpenCV 후보 검출로 대체하고 `structure_unavailable` 경고를 남긴다. 화면에 경고 토스트가 뜬다.
- **adapter가 다르면 실행 전에 막힌다.** 고정 기록과 SHA가 다르면 추론하지 않는다. OCR은 `configs/ocr_cv_final.lock.json`과 `deployment.json`/`binding.json`으로 확인하고, Qwen은 `configs/structure_qwen_lora.lock.json`으로 확인한다.

## 실행됐는지 확인하는 방법

웹 상단 "JSON 보기"를 열거나 결과 JSON에서 다음을 본다.

- `ocr.metadata.parent_adapter_sha256`, `ocr.metadata.english_adapter_sha256`: 1·2번 adapter
- `ocr.metadata.route_counts`: 영역별 분배 수
- `structure.metadata`: 그룹(diagram/formula/table)별 adapter, 생성 토큰 수, 시간, JSON 정상 여부, `adapter_sha256`
- `warnings`에 `structure_unavailable`이 없으면 Qwen 결과가 그대로 쓰인 것이다

## 관련 문서

- `docs/STRUCTURE_QWEN_WEB.md`: Qwen 구조 인식 연결과 결과 형식. 첫 문단의 "기본값은 OpenCV"는 자동 모드가 아닌 다른 OCR 모드에 해당한다.
- `docs/CV_FINAL_HANDOFF_2026-11-14.md`: 두 경로 OCR 최종 배포
- `docs/OCR_V2_VL_LORA_RESULTS.md`: 한국어 필기 LoRA 학습 결과
