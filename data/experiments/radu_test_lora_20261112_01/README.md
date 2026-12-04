# RADU test LoRA evaluation artifacts

Remote root: `/home/user/Desktop/RADU/data/experiments/radu_test_lora_20261112_01`.

The local folder contains copied reports and code, not the model weights or all crops. Full input/crop/prediction provenance stays in the remote root. No production selection or source file was replaced.

Read `REPORT.md` for numerical findings and `report/index.html` for all 184 synchronized GT/detector page screens with base and LoRA transcriptions. `metrics.json` contains the primary metrics; `supplemental-metrics.json` contains predeclared casefold sensitivity and paired page bootstrap. `verification.json` and `completion-manifest.json` describe completion and preservation checks. `regions.csv` and `pages.csv` preserve the full region/page denominators.

## Existing server connection

```bash
ssh user@100.116.246.125
cd /home/user/Desktop/RADU
```

## Reproduction in a new directory only

Create a fresh experiment root and copy `experiment.py` and `supplement.py` into it. The script rejects an already prepared input lock and existing prediction files. Keep the pre-generation audit and the exact fixed settings in `PLAN.md`; do not run any training command.

```bash
RADU_EVAL_DIR=/absolute/path/to/a/new/experiment
.cache/venvs/ocr-vl-lora/bin/python "$RADU_EVAL_DIR/experiment.py" --root "$RADU_EVAL_DIR" --stage selftest
.cache/venvs/ocr-vl-lora/bin/python "$RADU_EVAL_DIR/experiment.py" --root "$RADU_EVAL_DIR" --stage prepare
.cache/venvs/ocr-v2/bin/python "$RADU_EVAL_DIR/experiment.py" --root "$RADU_EVAL_DIR" --stage detect
.cache/venvs/ocr-vl-lora/bin/python "$RADU_EVAL_DIR/experiment.py" --root "$RADU_EVAL_DIR" --stage infer
.cache/venvs/ocr-vl-lora/bin/python "$RADU_EVAL_DIR/experiment.py" --root "$RADU_EVAL_DIR" --stage report
.cache/venvs/ocr-vl-lora/bin/python "$RADU_EVAL_DIR/supplement.py" "$RADU_EVAL_DIR"
```

Before inference, create a `pre-generation-audit.json` with the same fixed secondary policy documented in this run; `supplement.py` checks that policy. Source GT uses FC-A's native train/test COCO annotations according to each actual manifest image path and hdBPMN's native word XML. Do not pass the processed structure-only prompt to the OCR model or use BPMN semantic names as transcriptions.
