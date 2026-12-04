# RADU test LoRA evaluation plan

> Execution: perform the user's explicitly requested inference and evaluation in this session. This is an isolated experiment, not a production code change.

**Goal:** Evaluate the fixed selected PaddleOCR-VL-1.6 LoRA on all 184 RADU test pages.

**Architecture:** Recover existing publisher OCR GT from FC-A COCO text annotations and hdBPMN native word XML. Keep native annotation units separate. Compare base and fixed LoRA on identical GT crops and on identical frozen PP-OCRv6 detections. No training or setting search.

**Tech stack:** Existing remote ocr-v2 and ocr-vl-lora environments, PIL, PaddleX, PyTorch, PEFT, existing CER implementation.

**Spec:** User request in this conversation, 2026-11-12: run the tuned LoRA on RADU test and report performance.

## Constraints and review focus

- Remote repository: /home/user/Desktop/RADU. New artifacts only under data/experiments/radu_test_lora_20261112_01.
- Selected adapter file SHA256: ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5.
- Test manifest SHA256: 749b20792823b0fa01b90789a3fa6d86f50414555e1b5df583e13d5f3baab01b.
- OCR:, BF16/SDPA, batch 1, reseed 42 per input, greedy/beams 1, max_new_tokens 128, pixels 112896–200704.
- Keep missing annotations, failed calls and empty outputs visible. Do not substitute semantic BPMN names for transcriptions.
- FC-A text regions and hdBPMN words are distinct evaluation units; report each separately.
- Native GT is publisher GT, not newly human-verified page coverage or reading order.
- Word/line box mismatch precludes interpreting unmatched detections as confirmed FP or reporting naive word-to-line IoU F1.
- GT-associated detector CER is conditional on geometry matching; missing GT and unmatched detections have separate denominators.
- No paid services, downloads, package changes, model selection, crop correction, label correction or new optimizer steps.

## Tasks

- [x] Prepare: bind inputs/weights/code, verify all source hashes, recover native text GT, record exclusions and train overlap, create unchanged axis-aligned GT crops.
- [x] Detect: run frozen existing PP-OCRv6 detector once on all 184 pages; save raw polygons, ordered boxes, crops, errors and runtime.
- [x] Infer: run unchanged base and fixed LoRA once per GT/detector crop, preserving singleton-v1 and recording failures, generation limits and resource use.
- [x] Evaluate: native-unit CER, no-space CER, exact match; detector GT coverage and conditional recognition with fixed geometry assignment; per-page/region tables and visual review screens.
- [x] Verify: independent edit-distance recomputation, counts/input/weight preservation, locally accessible report. End with explicit limitations and completed/failed/N/A counts.

## Matching policy fixed before generation

For each GT region select at most one detector box covering at least 50% of GT area; prefer larger coverage, then larger IoU, then smaller detector area, then stable index. A detector may contain multiple GT words. Join assigned GT in deterministic y,x order with spaces; this is a geometry convention, not a validated reading-order annotation. CER on matched detector regions is reported separately from GT-crop CER and from GT detection coverage. Detections without native GT are retained in predictions but excluded from conditional CER.

## Execution findings

- Native annotations join all 184 selected pages without changing the processed split. FC-A selected test includes 37 upstream test images and 55 upstream train images, so lookup uses actual source directory and split-scoped COCO IDs. The failed first preparation and corrected join are recorded in PREPARATION_NOTES.md; no neural call informed that fix.
- 4,616 native GT crops: 693 FC-A text regions on 78 pages, 3,923 hdBPMN words on 92 pages. Fourteen FC-A pages have zero native text GT; retain their actual page output, mark CER N/A.
- Sixteen GT crops were visually inspected before generation. Publisher case differs from visible handwriting in some samples; freeze casefold CER as secondary sensitivity only, preserving primary case-sensitive CER and raw labels.
- Native text GT includes zero Hangul regions. This is an English/symbol diagram evaluation, not evidence about Korean handwriting.
- Existing detector produced 4,493 regions across all 184 pages, zero failures, 16.87 seconds excluding interpreter/import startup.
- Completed 9,109 inputs per arm, 18,218 calls total. Inference failures 0, generation-limit hits 0. Base inference 268.57s, LoRA inference 352.92s, excluding model load and preparation.
- CER improved on both native-unit GT sets; hdBPMN exact-word match decreased. Extreme-error visual samples show reduced TeX formatting as well as genuine omissions and incorrect word replacements. Keep these distinctions in the final interpretation; no operational model replacement.
