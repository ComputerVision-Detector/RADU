# RADU 선택형 LoRA OCR 연결·검증 보고서

작성일: 2026-11-12, Asia/Seoul. 워크스테이션 `/home/user/Desktop/RADU` 작업본에 반영했다.

## 반영 결과

- 신규 엔진: `paddleocrvl16lora` / 화면 표시 `PaddleOCR-VL 1.6 + LoRA (GPU)`.
- `none`, PP-OCRv6, 기존 PaddleOCR-VL Spotting, CLOVA와 기본값은 유지했다. 자동으로 LoRA로 전환하지 않는다.
- 새 엔진은 기존 PP-OCRv6 검출 → 기존 방식의 축 정렬 crop → 고정 LoRA OCR → 기존 RADU 구조·관계 복원 경로다.
- 기존 전처리·구조 검출·관계 복원·편집·저장·내보내기 로직, 데이터 라벨, 모델 가중치는 수정하지 않았다.
- Paddle 검출과 Torch/PEFT 인식은 기존 별도 환경에서 순차 실행한다. 새 패키지 설치·모델 다운로드·재학습은 없다.
- 고정 adapter SHA256: `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`. 설정·모델·processor·tokenizer·기존 인식 helper 등 22개 파일을 잠금값과 대조한다.
- 잘못된 CPU 선택, 환경/가중치 오류는 표시하며 다른 모델로 숨겨 전환하지 않는다. 출력 길이 한도와 미제공 confidence도 구분한다.

## 사용 방법

현재 검증용 미리보기: http://127.0.0.1:18084/ . Mac의 현재 SSH 연결을 통해 워크스테이션의 loopback 서버로 전달한다. 기존 외부 서비스나 별도 radu-v2-production 체크아웃은 바꾸지 않았다.

1. 이미지를 선택하고 텍스트 인식 엔진에서 `PaddleOCR-VL 1.6 + LoRA (GPU)`, 장치에서 `GPU 0`을 고른다.
2. `이미지 분석`을 누르면 기존 편집·구조 복원 흐름에서 결과를 볼 수 있다.
3. 분석 후 `OCR 비교 기준`에서 PP-OCRv6 또는 원본 PaddleOCR-VL을 고르고 `기존 엔진 · LoRA 비교`를 누른다.
4. 같은 전처리 이미지의 텍스트·검출 위치·소요 시간을 나란히 표시한다. 비교는 편집 문서를 변경하지 않는다.

미리보기는 이 실험의 격리 sessions/exports에 저장한다. 기존 사용자 문서 폴더를 바꾸지 않는다. 현재 SSH 연결에 의존하는 검증 서버이며 운영 배포를 의미하지 않는다.

## 검증 결과

- 신규 동작 테스트: 13/13 통과. 기능 작성 전 11개 RED를 확인했고, 코드 검토에서 찾은 자원 정리 문제도 2개 RED→GREEN 테스트로 검증했다.
- 실제 Chrome 브라우저: 10/10 통과. LoRA 선택, 분석 직후 비교 활성화, 원본 엔진으로 재전환, 같은 입력, 문서 불변, confidence/실패/길이 한도 표시를 확인했다. 길이 한도 UI 분기는 실제 응답을 복제한 테스트 fixture로 검사했으며 실제 출력이 잘린 척하지 않았다.
- 실제 GPU API: 공개 도식·무전사 도식·기존 한글/혼합 필기 5장 모두 정상. 3회의 실제 엔진 비교도 양쪽 성공, 저장 문서 byte 불변.
- 새 LoRA 문서의 JSON/SVG 내보내기도 HTTP200으로 검증했다.
- 원래 600개 추적 파일 중 관련 기존 파일 5개만 변경, 나머지 595개 해시 동일. 관련 신규 파일 5개 추가. 기존 .gitignore 수정 상태도 그대로다.
- 전체 Python suite: 236개 실행, 기존과 동일한 실패2·오류2·skip1. 아래 의존성 문제는 요청 범위 밖이므로 수정하지 않았다.

### 변경 전부터 있던 전체 suite 실패

- `test_multipage_korean_pdf`: 웹 환경에 reportlab 없음.
- `test_upload_save_and_pdf_uses_human_edits`: 같은 PDF 환경 문제로 503.
- `test_avif_and_heif_uploads_normalize_to_png`의 HEIF subtest: HEIF 디코더 없음.
- `test_both_adapters_active_but_only_vision_updates`: 웹 환경에 peft 없음. 실제 LoRA는 PEFT가 있는 별도 인식 환경에서 정상 실행됨.

## 기존 한글·혼합 OCR test 재검증

기존 test 17페이지의 235개 정답 crop을 사용했다. 새로운 독립 test가 아니고, 전체 페이지 검출·읽기 순서 정확도도 아니다. 새 production 인식 함수를 직접 재실행했으며 baseline도 같은 crop·정규화·singleton-v1로 새로 측정했다. 과거 batch4 점수를 before로 섞지 않았다.

| 범위 | crop 수 | 정답 문자 | 원본 CER | LoRA CER |
|---|---:|---:|---:|---:|
| 전체 | 235 | 4401 | 21.3588% | 15.3374% |
| without_hangul | 67 | 993 | 20.4431% | 15.4079% |
| mixed | 37 | 845 | 21.0651% | 12.6627% |
| hangul_no_ASCII_letters | 131 | 2563 | 21.8104% | 16.1920% |

- 완전 일치율: 13.6170% → 19.1489%.
- 기존 GT 기준 오류 수: 940 → 675. 별도 DP 편집 거리로 교차 검산했다.
- 영역별: 개선 113, 악화 42, 오류 수 동일 80.
- 모델/processor와 코드 잠금은 유지했다. GT나 crop을 보고 고치거나 새 optimizer step을 실행하지 않았다.

## 실패 원인: 확인된 것과 남은 불확실성

| 단계 | 관찰한 근거 | 해석 |
|---|---|---|
| 연결·환경 | 5장 API, 기존 엔진 비교, 고정 가중치 확인 모두 성공 | 이번 표본의 오류를 LoRA 미적용이나 환경 연결 실패로 설명할 근거는 없음 |
| 문자 인식 | `- Position_ids`를 LoRA가 `- Position 记录`로 출력 | 올바른 crop에서도 식별자·다국어 문자 치환 오류가 남음 |
| crop·GT 범위 | hf-0013-line-0019 crop에 윗줄 일부가 보이지만 GT는 아랫줄만 전사함 | 이 경우 추가 인식 문자를 전부 모델 환각으로 세면 안 됨. crop/정답 범위 문제이며 원본은 수정하지 않음 |
| 기존 구조 복원 | hdBPMN 표본에서 OpenCV 도형 후보314개, 고립 경고314개와 proposal_detector 경고 | 기존 제안형 구조 검출의 한계. 314개 전부를 확정 FP로 단정하지 않으며 LoRA 문자 모델 문제와 분리함 |
| 전처리·읽기 순서 | 별도 진단의 전처리 결과가 실제 backend input hash와 5/5 일치 | 엔진 비교 입력 불일치는 발견되지 않음. GT crop CER을 전체 페이지 CER로 확장하지 않음 |
| GT·출력 표기 | 기존 GT에 표기/범위 불확실성이 있고 기존 공개 도식 평가에는 LaTeX 직렬화 차이가 있었음 | CER 개선을 모든 단어와 문서 구조의 개선으로 해석하지 않음 |

오류 예시는 recognition-failure-examples.png와 recognition-cases.json에 보존했다. 사례를 보고 모델·정답·입력이나 판정 기준을 바꾸지 않았다.

## 개선 방향 — 이번에는 적용하지 않음

1. **crop/GT 범위부터 감사:** 보이는 윗줄·기호·헤더가 전사 범위와 맞는지 확인한다. 점수를 낮추려고 보이는 내용을 삭제하거나 자동 정답으로 덮어쓰지 않는다.
2. **단계별 공통 분모로 진단:** 같은 유효 GT에서 검출 누락·crop 잘림·문자 치환/삭제·읽기 순서를 따로 측정한다. GT 미연결 검출은 먼저 감사하고 전부 FP로 처리하지 않는다.
3. **인식 실패 유형 집중 검수:** 영문 식별자·숫자·한영 혼합·다른 문자 치환·내용 누락의 검수된 사례를 모은 뒤에 추가 튜닝의 필요성을 판단한다. 현재 고정 LoRA를 자동 재학습하지 않는다.
4. **구조 및 시간 병목은 별도 작업:** 기존 OpenCV 후보 과다와 관계 오류를 문자 인식과 분리한다. 한글 API 전체 처리24.8~26.3초와 OCR backend11.4~14.1초의 차이는 전처리/구조/준비/I/O 등을 포함하므로 단계별 profiling 후 개선한다. 이를 전부 모델 적재 시간으로 단정하지 않는다.

## 독립 코드 검토와 수정

- 분석 종료 뒤 비교 버튼이 비활성으로 남는 문제: 실제 브라우저 RED로 재현하고, 비교 버튼 상태만 갱신하는 helper로 수정.
- v6 비교 기준의 GPU 모델 캐시가 LoRA 실행 동안 남는 문제: 기준 엔진 전용 finally에서 기존 release 함수를 호출. 일반 v6 엔진 캐싱 동작은 그대로.
- 비교 창의 생성 길이 한도 경고 누락: 해당 엔진 패널과 상태에 경고 표시. 출력 텍스트는 보존.

## 산출물

- `integration.patch`, `before/`, `after/`, `installed-files.json`: 검토 가능한 변경과 보존 증거.
- `final-verification.json`: 595개 비관련 추적 파일, 모델22개 파일 및 데이터 보존 검사.
- `baseline-tests.log`, `final-suite.log`, `review-green-tests.log`, `browser-tests.json`: 테스트 결과.
- `smoke-*.json`, `comparison-*.json`, `pipeline-diagnostics.json`: 실제 API 결과·입력·시간·오류.
- `recognition-validation.json`, `recognition-cases.json`, `recognition-replay/`: 기존235 crop의 새 정량 평가.
- `browser-lora-selected.png`, `browser-comparison.png`: 실제 브라우저 화면.
- 서버의 전체 산출물 경로: `/home/user/Desktop/RADU/data/experiments/radu_lora_backend_integration_20261112_01`.
- 이 결과만으로 새로운 사람·필자·문서 유형에 대한 일반화나 독립 실사용 검증 완료를 주장하지 않는다.
