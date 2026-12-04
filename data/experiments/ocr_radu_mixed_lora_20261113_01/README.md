# RADU train 혼합 LoRA 실험

comparison.html을 열면 전체 validation과 조건부 test의 원본 페이지·고정 crop·GT·기존/추가 LoRA 출력을 검색·비교할 수 있다. 모델/위험층 필터는 화면만 바꾸며 실제 선택을 바꾸지 않는다. REPORT.md가 전체 해석이다.

- PLAN.md/data-lock.json: 신경망 실행 전 고정한 감사·학습·선택·입력·코드. pre-neural-lock-amendment.json은 첫 코드 리뷰의 실행 보호 보강이며 학습 입력/조건은 그대로다.
- audit.json/page-audit.json/crop-duplicates.json/held-train.json/native-exclusions.json: 구조 JSON과 원본 OCR 전사의 구분, 누수/중복/보류/N/A. VISUAL_AUDIT.md에32개 표본의 시각 검토와 잔여 불확실성을 기록했다.
- train-rows.json/validation-rows.json/test-rows.json: 원문/원 좌표/출처를 연결한 manifest. 경로는 실행 서버 /home/user/Desktop/RADU 기준이다.
- mixed-training/epoch-*-adapter 및 optimizer: 실제 추가 학습한 두 checkpoint와 optimizer/RNG. 기존 parent 파일은 유지한다.
- parent-validation/mixed-training/*-validation: 모든 validation 생성 원문과 동일 분모 점수. selection.json은 parent 포함 validation 선택이며 test로 재선택하지 않는다.
- test-parent/test-chosen: 새 후보가 validation 기준을 통과했을 때만 생성. 미통과면 final-not-run.json으로 남긴다.
- verification.json/analysis-verification.json/browser-verification.json: 원본 보존/GT·RGB/학습 동결/선택/독립 CER/브라우저 검증. resource-summary.json은 실제 자원·호출·시간과 합산 한계다.
- bundle-manifest.json/local-verification.json: 검토 묶음과 전송 후 파일 SHA 및 viewer 자산 검증.

검토 묶음은 새 실험 코드·결과·학습 adapter·평가 이미지/원본·공개 추출 crop을 포함한다. 원래 모델·환경·전체 기존 학습 원본은 중복 복사하지 않는다. Mac의 독립 학습 설치본을 의미하지 않는다. 운영 RADU backend의 고정 adapter 선택은 바꾸지 않았다.
