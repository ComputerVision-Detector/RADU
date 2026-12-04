# RADU 웹 · Qwen3-VL LoRA 구조 인식 연결 — 2026-11-16

사용 웹(`src/web`)의 "구조 인식 모델" 선택으로 도식·수식·표 LoRA를 쓸 수 있다. 기본값은 기존 OpenCV 후보 검출이며, 선택하지 않으면 기존 동작과 API 응답이 그대로다.

## 사용

| 웹 선택 | API `structure` | 요청 내용 | adapter |
|---|---|---|---|
| OpenCV 후보 검출 (기존, 기본) | `opencv` | — | — |
| 도식 | `qwen-diagram` | nodes, arrows, relations | checkpoint-6000 |
| 수식 | `qwen-formula` | formulas | checkpoint-18000 |
| 표 | `qwen-table` | tables | checkpoint-18000 |
| 도식 + 수식 + 표 | `qwen-all` | 위 세 요청을 차례로 | 둘 다 |

```text
POST /api/analyze?ocr_engine=paddleocrvl16routed&device=gpu:0&structure=qwen-diagram
```

GPU가 필요하다(CPU는 400). OCR 모드와 독립이라 자동·한국어 전용 모드와 함께 쓴다. PaddleOCR-VL 비교 모드(`paddleocrvl16`)는 RADU 구조를 실행하지 않으므로 이 선택도 적용되지 않는다. Qwen 실행이 실패하면 OpenCV 후보로 대체하고 `structure_unavailable` 경고를 남긴다.

## 결과 형식

- 노드 → `Box` (`shape`은 편집기 도형으로 매핑, 원래 종류는 `semantic_type`). pool·lane은 `flow_node: false`.
- 화살표 → `Arrow` (`start`/`end`가 있으면 그대로 사용).
- 관계 → 모델이 화살표의 source·target 노드를 모두 준 경우 그 값을 쓴다(`endpoint_method: model_relation`). 나머지는 기존 기하 추론.
- 수식 → `Text` (`semantic_type: formula`, `text`·`latex`에 LaTeX).
- 표 → 셀 상자가 있으면 셀마다 `Box` (`semantic_type: table-cell`, `row/col/rowspan/colspan`), 없으면 표 영역 `Box` 하나. 격자는 `structure.tables`에 남는다.
- OCR 텍스트는 지우거나 바꾸지 않는다. 기존 관계 분석이 위치로 도형·셀에 붙인다(`contains`). 수식 영역과 겹치는 OCR 줄도 그대로 남는다.
- `structure.metadata`에 그룹별 adapter, 생성 토큰 수, 시간, JSON 정상 여부, adapter SHA가 있다.

편집기에서 "관계 분석 실행"을 다시 누르면 기존 기하 추론만 적용된다(모델 관계와 `flow_node` 구분은 최초 분석에만 반영).

## 구성

- `src/cv/structure_qwen.py` — 실행, 결과 변환, 관계 결합.
- `src/cv/structure_qwen_worker.py` — `.cache/venvs/train`에서 실행되는 추론 프로세스. 프롬프트·해상도·디코딩은 `src/training/infer_image.py`와 같다(greedy, 최대 4096 토큰).
- `configs/structure_qwen_lora.lock.json` — adapter·설정 SHA 고정. 다르면 추론 전에 실패한다.
- `src/web/backend/app.py`, `src/web/frontend/index.html`, `app.js` — 선택지와 전달. 이 세 파일을 바꿨으므로 `configs/ocr_cv_final.lock.json`의 설치 파일 hash를 갱신했다(release `radu-cv-final-2026-11-16-structure`). OCR 모델·정책·frozen 실험 기록은 그대로다.
- `src/cv/relation.py`, `src/web/backend/analysis_worker.py`는 두 경로 OCR 실험의 `source-lock.json`이 고정하므로 수정하지 않았다. 구조 선택은 환경 변수 `RADU_STRUCTURE_MODEL`로 분석 프로세스에 전달한다.

## 실제 실행 확인 (validation 이미지, RTX 4090)

| 입력 | OCR / 구조 | 결과 | 전체 시간 |
|---|---|---|---:|
| FC-A `writer11_1` | 자동 / 도식 | 도형 8, 화살표 8, 모델 관계 8 (정답 8/8/8), OCR 15줄 | 31초 |
| IBEM `0002130_page01` | 자동 / 수식 | 수식 2 (정답 1), OCR 21줄 | 18초 |
| PubTabNet `PMC1201145_005_01` | 자동 / 표 | 표 영역 1 (셀 상자 없음), OCR 102줄 | 42초 |
| cTDaR `t00110` (worker 직접) | — / 표 | 셀 131 (정답 131) | 74초 |
| 한국어 필기 `hf-0137` | 한국어 전용 / 전체 | 도형·셀 55, 화살표 16, 수식 1, OCR 90줄 | 73초 |
| hdBPMN `ex00_writer0065` | 자동 / 전체 | 도형 10, 화살표 9, 관계 9 + 수식 1·셀 4 오검출 | 38초 |

개수만 비교한 기능 확인이며 정확도 평가가 아니다. 정확도는 `data/benchmark/radu_final_eval/REPORT.md`(validation)를 따른다.

## 한계

- 학습 이미지는 도식·수식·표가 각각 따로 있는 자료다. 한 장에 섞인 문서와 한국어 필기 노트는 검증하지 않았다.
- "전체"는 세 요청을 모두 보내므로 해당 내용이 없는 이미지에서도 수식·표를 만들어낼 수 있다(위 hdBPMN 사례). 이미지 종류를 알면 해당 항목만 선택한다.
- 큰 표는 출력이 길어 1분 이상 걸린다. 4096 토큰에서 잘리면 읽을 수 있는 항목만 배치하고 `structure_truncated` 경고를 남긴다.
- test split 평가는 여전히 하지 않았다.
- GPU 메모리는 약 9.4GB를 쓴다. 요청마다 모델을 새로 적재한다(적재 약 2~7초).

## 라벨 데이터셋 정답 대조 (2026-11-16 추가)

웹 왼쪽 "라벨 데이터셋 (Hugging Face)"에서 직접 라벨링한 노트 페이지를 골라 분석 결과를 정답과 대조한다.

1. 페이지 선택 → "불러오기" (원본 이미지가 입력 이미지로 들어간다)
2. OCR 모드·구조 모델을 고르고 "이미지 분석" → 분석이 끝나면 자동 채점, 요약이 선택 아래에 표시된다
3. "정답 대조" → 정답 박스·예측 박스와 줄별 정답/예측/CER 표

- 이미지: `hakuuung/HybridOCR_CustomNotes` @ `93f3a5c0` 163쪽. 로컬 복원본(`data/processed/ocr_v2/originals/images`)을 쓰고, 없으면 고정 revision에서 내려받아 hash를 확인한다.
- 라벨: Hugging Face 저장소에는 이미지만 있다. 정답은 라벨링 웹이 저장한 `RADU/labeling-data` 브랜치 `50aca983`의 고정 빌드(`data/processed/ocr_v2/pilot-v2/pages.jsonl`)다. 새 라벨을 반영하려면 그 빌드를 다시 만들어야 한다.
- 채점: `src/evaluation/ocr_v2`의 매칭(IoU 0.5, 최대 매칭)과 CER 정의(NFC, 공백 병합)를 그대로 쓴다. 보류 영역은 채점하지 않고 그 안의 예측은 무시한다.
  - 전체 영역 CER: 검출되지 않은 정답 줄을 전부 삭제로 계산
  - 일치 영역 CER: 매칭된 줄만
  - 페이지 CER: 예측 전체를 OCR 순서로 이어 정답 전체와 비교 (순서·정답 밖 예측 포함)
- 전처리가 페이지를 회전·원근 보정하므로(표본 41쪽 중 34쪽 회전) 정답 박스를 같은 변환으로 옮겨 대조한다.
- API: `GET /api/labeled-dataset`, `GET /api/labeled-dataset/{id}/image`, `POST /api/sessions/{session_id}/evaluate-labels?page={id}`. 세션의 원본이 해당 페이지와 픽셀 단위로 같지 않으면 409.
- 코드: `src/web/backend/labeled_dataset.py`, `src/web/frontend/labeled-dataset.js`, `labeled-dataset.css`.

한계: 라벨은 텍스트 줄(text/formula/symbol 유형 추정)뿐이라 도식·표 구조와 수식 LaTeX는 채점하지 않는다. train 129쪽은 한국어 LoRA 학습에 쓰였고, split은 필자 독립성이 확인되지 않은 임시 분할이다. 라벨이 없는 글씨(미라벨 줄, 뒷면 비침)를 읽은 결과는 "정답 밖 예측"으로 집계된다. 한 페이지 점수이며 문서의 test 수치를 대체하지 않는다.

## 자동 모드 기본값과 프로젝트 데이터셋 (2026-11-16 추가)

- 웹에서 OCR이 "자동 모드"이면 구조 인식 모델이 "도식 + 수식 + 표"(`qwen-all`)로 시작한다. 다른 OCR 모드로 바꾸면 OpenCV로 돌아가고, 구조 인식 모델을 직접 고른 뒤에는 그 선택을 유지한다. API의 `structure` 기본값은 계속 `opencv`다.
- `qwen-all`은 해당 내용이 없는 이미지에서도 수식·표를 만들어낼 수 있다(FC-A `writer12_10b`: 수식 1개와 페이지 전체 표 1개 오검출). 이미지 종류를 알면 해당 항목만 고른다.
- "프로젝트 데이터셋"에서 `data/processed/radu_final`의 validation·test 이미지(16개 source, 5,088장)를 골라 입력으로 불러온다. train(약 187만 행)은 목록에 넣지 않았다. 불러오기만 하며, 구조 정답과의 자동 채점은 없다(목록에 정답 개수만 표시).
- API: `GET /api/local-datasets`, `GET /api/local-datasets/{source}/{split}`, `GET /api/local-datasets/image?id=`. 코드: `src/web/backend/local_dataset.py`, `src/web/frontend/local-dataset.js`.

## 비교 결과 다시 보기와 LoRA 목록 (2026-11-16 추가)

- "기존 엔진 · LoRA 비교"를 한 번 실행하면 결과를 브라우저에 보관하고, 그 아래 "비교 결과 다시 보기" 버튼으로 다시 연다. 같은 이미지를 다시 분석해도 유지되고, 다른 이미지·문서(이미지 선택, 데이터셋 불러오기, JSON·문서 열기, 빈 캔버스, 템플릿)를 불러오면 지워진다. 새로고침하면 사라진다(서버에는 저장하지 않는다).
- 비교의 LoRA 쪽은 한국어 필기 LoRA(`paddleocrvl16lora`)다. 왼쪽 "연결된 LoRA 모델 4개"와 비교 창 아래에 전체 목록이 있다.

| LoRA | 기반 | 설정 | 학습 자료 | 쓰이는 곳 | 경로 |
|---|---|---|---|---|---|
| 한국어 필기 | PaddleOCR-VL 1.6 | r8 / α16 | 직접 라벨링한 노트 train 129쪽, epoch 3 선택 (validation CER 14.2%) | 한국어 전용 모드, 자동 모드 기본 경로, OCR 비교 | `data/experiments/ocr_v2_vl_lora/train/best-adapter` |
| 영문·도식 글자 | PaddleOCR-VL 1.6 | r8 / α16 | 공개 데이터 전사 9,920개, epoch 2 | 자동 모드의 글자 영역별 선택 | `data/experiments/ocr_radu_dual_route_20261113_01/epoch-2-adapter` |
| Qwen3-VL 도식 | Qwen3-VL-4B-Instruct | r16 / α32 | 16개 source, step 6,000 | 구조 인식 "도식" | `models/radu/qwen3-vl-4b-lora-final/checkpoint-6000` |
| Qwen3-VL 수식·표 | Qwen3-VL-4B-Instruct | r16 / α32 | 같은 학습, step 18,000 | 구조 인식 "수식", "표" | `models/radu/qwen3-vl-4b-lora-final/checkpoint-18000` |

## 결과 JSON 바로 보기 (2026-11-16 추가)

상단 "JSON 보기"는 지금 문서(분석 결과와 이후 편집 내용)를 창에서 JSON으로 보여 준다. 처음에는 `flow`(작업 순서, 아래 절)를 보여 주고, 전체 문서 또는 `elements`·`relations`·`ocr`·`structure`·`warnings`만 골라 볼 수도 있다. 복사와 파일 저장을 지원한다. `ocr`·`structure`는 분석 당시 모델이 반환한 원본 기록이라 편집해도 바뀌지 않고, 편집 결과는 `flow`·`elements`·`relations`에 있다. 모델별 adapter·시간 기록은 `ocr.metadata`와 `structure.metadata`에 있다. 서버 요청 없이 브라우저의 문서를 그대로 보여 준다.

## RADU 복원과 작업 순서 `flow` (2026-11-18 추가)

"RADU 복원"은 화면을 둘로 나눈다. 왼쪽은 원본 사진 위에 인식 결과를 그린 참고 화면(오버레이 보기와 같음)이고, 오른쪽은 빈 캔버스에 도형·글자·화살표를 다시 그리고 화살표 방향으로 정한 작업 순서 번호를 붙인 편집 화면이다. 두 쪽은 같은 문서를 보여 주므로 오른쪽에서 고친 내용이 왼쪽에도 반영되고, 왼쪽에서 요소를 누르면 오른쪽에서 선택된다. 같은 글자라도 화살표 방향에 따라 순서가 달라진다. `6G → 스타링크`는 6G가 먼저고 `6G ← 스타링크`는 스타링크가 먼저다. 흐름별 단계 목록은 "관계" 탭 맨 위에 있다.

- OCR 화살표 기호: 인식 글자 속 `→ ← ↑ ↓ ↔ ↕`와 `->`·`=>`·`<-`. 줄 안의 화살표는 그 줄을 단계로 나누고, 줄 앞·뒤의 화살표는 옆 글자와 잇고, 따로 떨어진 `↓`·`↑`는 위·아래의 가장 가까운 글자와 잇는다. 화살표 옆의 짧은 글자(`↓T`의 `T`)는 연결 라벨이 된다.
- 도식 화살표: 구조 인식의 `flows_to` 관계로 상자를 잇는다. 상자 안 글자가 그 단계의 이름이 된다.
- 순서: 연결을 따라 위상 정렬하고, 앞뒤가 정해지지 않은 단계는 읽기 순서(위→아래, 왼→오른)로 둔다. 되돌아가는 연결은 반복(`loop`)으로 표시한다.

`flow`는 편집(이동, 글자 수정, 화살표 반전, 실행 취소)할 때마다 다시 계산되고, 자동 저장과 내보내기에 함께 들어간다. `sequences`는 흐름별 단계, `nodes`는 단계와 원래 요소(`element_id`), `edges`는 연결이다. `edges`의 `via`는 출처를 나타낸다: `ocr_symbol`(OCR 기호), `diagram_arrow`(도식 화살표), `link`(화살표 요소 없는 `flows_to` 관계). `unresolved`는 이어 줄 대상을 찾지 못한 화살표다.

편집기에서 상자를 옮기면 안의 글자가 함께 움직인다. 화살표가 든 글자는 "요소 속성"의 "글자 속 화살표 방향 반전"으로 방향을 바꿀 수 있다. 페이지 절반 이상을 덮는 요소는 맨 아래에 그려서 다른 요소를 고를 때 걸리지 않는다.

- `src/web/frontend/flow-restore.js`(`RaduFlow`)는 연결과 순서를 계산한다. 테스트는 `tests/web_flow_restore_test.js`다.
- `src/web/frontend/restore-view.css`는 복원 화면 스타일이다.
- `index.html`·`app.js`를 바꿨으므로 `configs/ocr_cv_final.lock.json`의 설치 파일 hash를 갱신했다(release `radu-cv-final-2026-11-18-side-by-side`). OCR 모델·정책·frozen 실험 기록은 그대로다.
