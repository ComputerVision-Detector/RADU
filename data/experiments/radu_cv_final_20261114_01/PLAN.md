# RADU CV 최종 웹 모드 적용 계획

> **For agentic workers:** superpowers:executing-plans로 진행한다. 사용자가 지정한 두 모드와 최종 전달 범위를 구현한다.

**Goal:** 웹 기본 자동 모드와 기존 LoRA 한국어 전용 모드를 제공하고 실제 웹 요청·추론·RADU 결과를 검증해 CV 최종 인계 자료를 작성한다.
**Architecture:** 기존 engine ID paddleocrvl16routed(현재 HOG+고정2LoRA), paddleocrvl16lora(기존 고정LoRA)를 그대로 사용한다. UI 이름/기본 선택과 GPU0 선택 동작만 바꾼다. 기존 API default none와 legacy 엔진은 유지한다. 최근 guard/precision/balanced CNN 후보를 웹에 연결하지 않는다.
**Tech Stack:** 기존 FastAPI·HTML/JS·Paddle detector·Torch/PEFT 환경. 설치·학습·유료 서비스 없음.
**Spec:** 사용자 2026-11-14: 기존 LoRA/GT 고정, RADU 웹 자동/한국어 전용 선택, 최근 후보는 진단 보관, 다른 부분 고정, 동작 검증, CV 최종과 팀원 전달문.

## 범위와 보존

- 서버 기준 /home/user/Desktop/RADU. 현재 feature branch와 기존 변경을 보존하고 before snapshot을 남긴다. 신규 /home/data/radu_cv_final_20261114_01에서 시험/결과를 보관한다.
- 서버는 frontend/index.html, app.js와 필요한 배포검증 연결만 변경한다. CSS·검출·crop·읽기순서·LoRA·라우터 모델/정책·GT·최근 실험 폴더는 그대로다.
- Mac 작업본은 이전 서버 OCR integration이 누락되어 있다. Normalized diff가 OCR 추가뿐임을 확인한 ocr_engine/backend/frontend 및 신규 OCR 의존 코드·config·tests만 동기화한다. CRLF/LF를 보존하고 다른 기존 변경을 덮어쓰지 않는다.
- 기존 src/cv/ocr_dual_route_worker는 이전 deployment.json의 installed_files(웹 파일 포함)를 검사한다. 원래 deployment/실험 파일을 고치지 않고 별도 configs/ocr_cv_final.lock.json으로 같은 원래 deployment SHA·같은 모델 identity·같은 frozen files를 고정하고 승인한 설치 파일 hash만 새 버전으로 검증한다. 추론·알고리즘·수치 설정은 변경하지 않는다. Binding 누락·불일치는 실행 전에 실패한다.
- 기존 한국어LoRA ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5, 영문LoRA9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05와 base/GT/진단 산출물을 hash로 보존한다. 추가 optimizer0.

## UI/호환 동작

- 처리 모드의 첫 선택은 자동 모드(혼합 문서). 두 번째는 한국어 전용 모드(기존LoRA). 기존 none/v6/baseVL/CLOVA는 기존 엔진 그룹에 같은 ID로 유지한다.
- 두 최종 모드는 GPU0만 선택 가능하게 하고, legacy로 돌아가면 이전 legacy 장치 선택을 복원한다. API query/응답 계약과 기본none은 바꾸지 않는다. Mode selection은 모델을 자동 재학습/갱신하지 않는다.
- 최근 CNN 후보들은 기존 실험 디렉터리에 진단용으로만 보존하며 웹 선택지/기본 경로에는 추가하지 않는다.

## 단계와 검증

- [x] 새 UI/모드/API dispatch/배포 binding 회귀 시험을 RED로 확인한다. 기존 OCR 테스트와 CV/editor baseline을 검사한다.
- [x] HTML/JS와 별도 release binding 검증을 최소 구현한다. CPU 회귀 시험 GREEN과 모델/GT/진단 hash 보존을 확인한다.
- [x] Canonical 서버 파일에 적용하고 별도 미사용 Tailscale 포트에서 RADU를 실행한다. 기존8000은 다른 서비스가 사용하므로 건드리지 않는다.
- [x] Headless Chrome의 실제 화면에서 두 모드·GPU0·legacy복원·기본모드·진단 미노출을 확인한다. 고정 한국어/영문2페이지×2모드를 실제 업로드/버튼/HTTP로 실행한다. Auto는 원래두LoRA, Korean은전체bbox기존LoRA인지 metadata/route/텍스트/순서/Text관계로 검증한다. 신경망 전 GPU자원 확인, 새계산은 이4문서만이다.
- [x] 저장/재열기와 보기/편집 기존 JS 회귀를 적절히 검사한다. 독립 reviewer·최종 hash·스크린샷·서버로그·테스트·실제API 결과를 보관한다.
- [x] docs/CV_FINAL_HANDOFF_2026-11-14.md 및 팀 전달문 작성. 구현·실제검증과 이전 OCR 성능평가를 구분하고 한계·checkpoint·실행 URL을 명시한다. 팀에 직접 전송하거나 Git push하지 않는다.

## Review Focus

자동이 새CNN후보로 바뀌지 않는가; 한국어가전체bbox기존LoRA인가; UI변경을위해원래모델 binding을풀지않는가; API/legacy와편집 기능이유지되는가; 실제웹요청과GPU추론을검증했는가; 이미본test/수식plain전사한계를정확히인계하는가.
