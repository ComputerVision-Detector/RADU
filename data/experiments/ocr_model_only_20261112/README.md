# OCR 모델 전용 튜닝 — 실행/산출물

검출기·crop·전처리·읽기 순서·원본 라벨은 그대로 두고, 최초 선택 언어 LoRA에서 출발한 두 인식 모델 후보만 학습한다. 기존 운영 모델 선택은 변경하지 않는다. 계획은 출력 확인 전 plan.json으로 고정했다.

```bash
# 새 run 경로 필수. 기존 산출물은 덮어쓰기 거절.
export OCR_MODEL_RUN=/absolute/path/to/new-run
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage prepare
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage baseline
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage smoke --arm latin_weighted_parent_KL
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage train --arm latin_weighted
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage train --arm latin_weighted_parent_KL
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_model_only_verify --root "$OCR_MODEL_RUN" --stage freeze
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage select
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_model_only_verify --root "$OCR_MODEL_RUN" --stage check
.cache/venvs/ocr-vl-lora/bin/python -m src.training.ocr_model_only --root "$OCR_MODEL_RUN" --stage final
.cache/venvs/ocr-vl-lora/bin/python -m src.evaluation.ocr_model_only_report --root "$OCR_MODEL_RUN"
```

- plan.json: 두 후보의 목적함수·학습량·validation 선택 규칙·test 제한.
- input-lock.json: 원본 base/adapter/processor/tokenizer/crop/라벨/분할 및 기존 CV·평가 코드 hash. 학습행/평가행 해시와 실행 소스도 고정.
- parent-validation/: 새 singleton-v1 기준선. parent-repeat/: 첫4입력 반복.
- smoke-latin_weighted_parent_KL/: 본 학습과 분리한8입력/1step 갱신·동결·재로딩 확인.
- latin_weighted/, latin_weighted_parent_KL/: 각2epoch 실제 checkpoint·optimizer·validation 예측·동결·재로딩 검증.
- trained-candidate-lock.json: 학습된 checkpoint/config hash. selection.json은 test 확인 전에 생성.
- selected-verification.json: 선택 checkpoint를 fresh base에 재로딩한 별도 검증.
- diagnostic235*: validation에서 새 후보가 통과한 경우에만 실행하는 재사용 진단 평가. 미통과면 final-not-run.json을 남기며 원래 부모 유지.
- summary/: 후보별 표·영역별 출력/오류 변화·언어 구성별 점수·페이지 bootstrap. 외부 일반화 증거로 보지 않는다.
- REPORT.md: 완료 후의 실제 결과와 한계. 새 인간 검수나 원문 교정은 하지 않는다.
