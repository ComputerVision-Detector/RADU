# RADU CV 최종 웹 적용 결과 — 2026-11-14

RADU 웹에 현재 bbox 라우터의 자동 모드와 기존 LoRA의 한국어 전용 모드를 연결했다. 최근 한국어 보호/precision/균형 학습 CNN 후보는 진단용으로 보존했다. 운영 모델·라우터 정책·검출·crop·읽기 순서는 변경하지 않았다.

접속: http://100.116.246.125:8860 (같은 Tailscale 네트워크에서 접근).
서버 기준 경로: `/home/user/Desktop/RADU`.
인계 문서: `docs/CV_FINAL_HANDOFF_2026-11-14.md`.

## 반영 범위

- 웹 기본 선택 `paddleocrvl16routed`: 기존 HOG 라우터가 기존 한국어 중심 LoRA와 영문·도식 LoRA를 bbox별 선택.
- 한국어 전용 `paddleocrvl16lora`: 모든 텍스트 영역에 기존 LoRA 적용.
- 두 최종 모드는 GPU0 사용. 기존 엔진 선택과 CPU/GPU1 복원 동작, API 기본 `none`은 유지.
- canonical 서버의 기존 파일 변경은 `src/web/frontend/index.html`, `src/web/frontend/app.js`, `src/cv/ocr_dual_route_worker.py` 3개뿐이다.
- worker 변경은 웹 파일까지 검사하던 원래 배포 검증에 별도 release binding을 연결한 것이다. 원래 deployment, frozen 모델/정책 파일, 두 expert identity 및 승인 설치 파일 hash를 계속 검사한다. 알고리즘·수치 동작을 변경하지 않았다.
- 신규 파일은 `configs/ocr_cv_final.lock.json`, `tests/test_cv_final_modes.py`, 인계 문서다. Mac의 이전 OCR 통합 누락분만 canonical 서버와 동기화했다. 전후 snapshot으로 이번 변경과 기존 dirty 상태를 구분한다.

## 실제 동작 검증

Headless Chrome의 실제 파일 선택/분석/저장 UI와 실제 GPU 모델을 사용했다. 모델 응답 mock 없음.

| 입력 | 모드 | OCR 영역 | 실제 route |
|---|---|---:|---|
| 한국어 hf-0137 | 자동 | 83 | parent 56 / diagram 27 |
| 한국어 hf-0137 | 한국어 전용 | 83 | 기존 LoRA만 |
| 영문 도식 ex07_writer0088 | 자동 | 20 | parent 1 / diagram 19 |
| 영문 도식 ex07_writer0088 | 한국어 전용 | 20 | 기존 LoRA만 |

4조건/206영역 추론, 동일 입력의 bbox/순서 일치, 모델 SHA와 release identity, Text 개수, 저장 후 재조회 데이터 유지, GPU0 선택과 legacy 장치 복원, 진단 후보 미노출, JS 오류 없음을 확인했다. 11개 E2E 판정이 모두 통과했다. 결과 화면도 직접 시각 검토했다.

초기 첫 요청은 추론/HTTP200까지 성공했으나 DevTools 캐시에서 응답 본문을 가져오지 못했다. 저장된 같은 세션을 복구하고 QA 수집기를 수정했다. 그 요청의 UI wall time은 null로 남겼고 재추론하지 않았다. 원본 실패 로그와 수집기 모두 보존했다.

## 회귀 및 보존 확인

- 새 모드/release 6개, 기존 LoRA/API 13개, 기존 분석 6개 통과: Python 25개.
- 기존 editor-model 4개 통과. Node VM에서 Deno.test 수집 어댑터 사용. 프런트 JS 구문 검사 통과.
- 이미지 업로드 10개 시험 중 HEIF 디코더 누락 1건 실패. 수정 전 backend에서도 재현했다. PNG/JPG 실제 업로드는 통과했고 패키지는 변경하지 않았다.
- 29,908개 보호 파일 hash 동일: 기존 LoRA·base·GT·입력·원래 deployment·진단 실험 기록 보존. optimizer step 0, GT 수정 0.
- 원래 deployment SHA `ada51f815b41e3396a8bcd1bd02a1ca979421807fb95ca2009c0f13d3c57550f` 유지.
- 이번 release `radu-cv-final-2026-11-14`, binding SHA `b83086f4e5228d46d86a0a9c6593fb19d4d6608a8d36fafbf503bbab52cba83d`.
- 최종 health ok. 추론 종료 후 GPU에는 기존 GNOME 프로세스만 남았다. 웹 프로세스는 `server-pid.json`에 기록한 전용 포트에서 유지한다. 기존 다른 서비스는 변경하지 않았다.

## 한계와 최종 판단

이번 변경은 CV 최종 웹 연결과 모드 전환의 기능 검증이다. 새 독립 정확도 시험이나 OCR 품질 향상을 주장하지 않는다. 자동은 혼합 문서 기본값, 한국어 전용은 문서 언어를 아는 경우의 기존 LoRA 고정 경로로 제공한다. 최근 CNN 후보는 운영으로 승격하지 않았다.

OCR 결과는 원본 대조가 필요하다. 수식은 일반 텍스트 전사만 평가했으며 LaTeX/구조 인식은 검증되지 않았다. HEIF 입력은 PNG/JPG로 변환해야 한다. 모델은 워크스테이션에 있으며 다른 경로로 이식할 때 환경·절대 경로 binding을 재검증해야 한다. 웹/API를 고정한 release 파일 변경 시 새 hash 검증이 필요하다.

실제 증거: `verification.json`, `web-e2e.json`, `http-results/`, screenshots, 테스트 로그, `server-log-final-snapshot.log`, `server-before/`, `server-after/`. `evidence-manifest.json`은 묶음의 정적 파일 hash다. 실행 중인 `server.log`는 snapshot으로 보관하여 묶음 검증에서 제외한다. 팀에 외부 메시지를 보내거나 Git push하지 않았다.
