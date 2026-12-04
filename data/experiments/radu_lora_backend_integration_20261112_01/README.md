# Optional fixed LoRA OCR integration

Implementation is already applied to `/home/user/Desktop/RADU` on the workstation. The Mac source checkout with the user's existing edits was not overwritten. `before/` and `after/` are review copies, not separately runnable app roots. `integration.patch` is for review; do not apply it again to the already changed server checkout.

Read `REPORT.md` for validation, measured OCR results, known failures and improvement priorities. `final-verification.json` records preservation of all 595 unrelated tracked files, the selected adapter/model binding and test results. Weights and datasets are not included in the portable report bundle.

The live verification UI is forwarded to `http://127.0.0.1:18084/` on this Mac. It uses this experiment's isolated `sessions/` and `exports/`. It leaves existing documents and the separate production checkout/services unchanged. Availability depends on the current SSH connection; it is not a persistent production deployment.

In the UI, choose **PaddleOCR-VL 1.6 + LoRA (GPU)** and **GPU 0**, then analyze. After analysis, choose a local comparison baseline and click **기존 엔진 · LoRA 비교**. Comparison does not modify the edited document.

Primary evidence: `review-green-tests.log` (13 tests), `browser-tests.json` (10 browser checks), `smoke-complete.json` (5 actual GPU/API pages and 3 actual engine comparisons), `recognition-validation.json` (production recognizer replay of existing 235 GT crops), `recognition-diagnostics.json` (independent DP and failure cases), and `export-smoke.json` (JSON/SVG output).

The whole Python suite still has the same four pre-existing PDF/reportlab, HEIF and web-environment PEFT failures/errors. These unrelated dependencies were not installed or changed. The LoRA runtime uses the existing separate PEFT environment and passed actual inference checks.

Portable results exclude the live preview's sessions, exports, browser profile and active server log. Full files remain in the experiment directory on the server; `server-validation.log` is an immutable log snapshot.
