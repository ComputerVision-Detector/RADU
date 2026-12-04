# OCR recognizer-only tuning contract

2026-11-12 사용자가 요청한 OCR 모델 전용 튜닝이다. 검출·crop·전처리·읽기 순서·기존 라벨·운영 선택은 변경하지 않는다.

- Parent: first PaddleOCR-VL1.6 language LoRA; weight SHA256 ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5.
- Same existing 2341 clean training crops (AI-provisional labels), validation244/14 pages/5613 NFC characters. No new review/GT edits. Train and validation pages disjoint.
- Both candidates start independently from original parent, never from the other candidate.
- A: CE with 1.5x weight for gold completion tokens whose tokenizer-decoded text contains ASCII letters; other tokens weight1. No text/case normalization or language-model correction.
- B: same CE + 0.1 KL(parent || student), temperature1, on identical train completion positions. Frozen parent is a teacher, not a source of new labels. Gold labels unchanged.
- 2 epochs each, batch2/accumulation4, AdamW1e-5/weight_decay0.01, warmup10 updates then cosine to0.1xLR, seed42, clip1. Only existing language attention LoRA trainable. Vision/projector/base frozen.
- Image settings and decoder fixed. Evaluation uses pre-established singleton-v1 (batch1, seed42 per input). Historical batch4 metrics are not used as the before condition.
- Selection: original parent remains candidate. Strictly lower validation micro CER; no-space CER and Latin-including-mixed CER must not worsen; Korean-only CER may rise at most0.5 percentage point. Minimum passing CER wins. Ties retain parent. This is exploratory selection on repeatedly used validation.
- Test235 is already reused diagnostic. It is read/evaluated only after selection if a new candidate passes. No test-driven reselection.
- Training smoke has its own one-step checkpoint. It is never used as a training parent or selected candidate.
- Every phase uses a new output path; old source/model/data artifacts are hash locked. No deployment, remote label writes, push, new paid resource or model download.
