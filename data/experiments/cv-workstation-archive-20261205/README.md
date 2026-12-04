# RADU CV 워크스테이션 실험 보관

검출, 전처리, crop, OCR, 읽기 순서, 도형·화살표·관계 및 이를 검증한 실험의 워크스테이션 자료입니다.
기존 RADU 워크스테이션 브랜치의 코드와 문서를 기준으로 실행 설정, 점수, 예측, 로그와 검수 근거를 추가했습니다.

- [기존 CV 실험 재검토](../../../docs/CV_EXPERIMENT_REVIEW_2026-11-12.md)
- [최종 CV 구성 인계](../../../docs/CV_FINAL_HANDOFF_2026-11-14.md)
- [초기 CV 브랜치](https://github.com/ComputerVision-Detector/RADU/tree/feat/cv)
- [보관 파일과 SHA-256](manifest.json)

기존 경로의 파일과 내용이 같으면 그대로 참조합니다. 내용이 다른 워크스테이션 버전은 workstation-variants 폴더에 보관했습니다.
배포·검수 압축본에서 발견한 고유 텍스트 자료는 portable 폴더에 있습니다.
원본 이미지와 crop, 모델 가중치, 가상환경, 바이너리 번들은 제외했습니다. 파일별 실험 결과에는 모델의 OCR 예측과 평가용 참조 전사가 포함될 수 있습니다.

## 실험과 증빙

| 입력 묶음 | 새 파일 | 기존 커밋과 동일 |
| --- | ---: | ---: |
| cv_archive_review_20261112 | 5 | 2 |
| dataset-provenance | 16 | 0 |
| existing-cv-docs | 0 | 170 |
| hf_visual | 1 | 0 |
| hybridocr-report-site | 25 | 0 |
| ocr_auto_diagnostic_review_20261112_01 | 18 | 9 |
| ocr_bbox_router_20261113_01 | 121 | 29 |
| ocr_human_review_synthesis_20261112_01 | 10 | 6 |
| ocr_korean_router_balanced_20261114_01 | 87 | 32 |
| ocr_korean_router_guard_20261113_01 | 79 | 33 |
| ocr_korean_router_precision_20261113_01 | 90 | 33 |
| ocr_layout_guard_refinement_20261113_01 | 71 | 20 |
| ocr_model_only_20261112 | 78 | 10 |
| ocr_multiline_comparison_20261112_01 | 35 | 12 |
| ocr_page_audit_boundary_v1 | 43 | 9 |
| ocr_page_audit_replay_20261111 | 18 | 2 |
| ocr_page_audit_replay_20261111_v2 | 43 | 14 |
| ocr_page_audit_scope_recovery_v1 | 32 | 8 |
| ocr_page_audit_v1 | 53 | 11 |
| ocr_radu_dual_route_20261113_01 | 134 | 48 |
| ocr_radu_mixed_lora_20261113_01 | 109 | 21 |
| ocr_review_batch_20261111 | 174 | 18 |
| ocr_textline_refinement_20261112_01 | 51 | 14 |
| ocr_v2_korean | 92 | 1 |
| ocr_v2_vl_lora | 64 | 1 |
| ocr_v2_vl_lora_round2 | 86 | 6 |
| ocr_v2_vl_lora_round3 | 73 | 17 |
| processed-ocr_v2 | 78 | 0 |
| radu_cv_final_20261114_01 | 30 | 41 |
| radu_final_eval | 0 | 18 |
| radu_lora_backend_integration_20261112_01 | 84 | 31 |
| radu_test_lora_20261112_01 | 36 | 10 |
| regions_v1 | 5 | 0 |
| regions_v2 | 166 | 0 |
| rule-based-structure | 0 | 6 |
| shared146_v1 | 54 | 0 |
| shared_labels_20261023 | 1029 | 0 |
