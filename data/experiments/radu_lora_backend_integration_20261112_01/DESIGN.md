# Fixed LoRA OCR integration

User authorized the existing selected LoRA as an optional RADU OCR backend, preserving existing engines and all other processing, plus verification and failure diagnosis.

Implement `paddleocrvl16lora` as a new engine. Preserve `none`, PP-OCRv6, original PaddleOCR-VL spotting and CLOVA behavior and defaults. New engine: unchanged PP-OCRv6 detection, axis-aligned original-pixel crops, frozen selected Torch/PEFT LoRA recognition using the existing load/encode helpers and singleton-v1. Paddle and Torch run sequentially in their existing separate environments. Hash drift, missing environments and unsupported CPU selection produce visible failures; do not silently fall back or retrain.

Use the existing web engine dropdown and add an explicit comparison action after an image session exists. Comparison reads the saved original, applies the same existing preprocessing once, supplies copies of the same pixels to the chosen local baseline and LoRA, and shows text/box results side by side without changing the edited document. Comparison is of complete engine paths, not a causal estimate of LoRA alone; no accuracy score without GT.

Edit only OCR engine dispatch, new LoRA adapter/worker, engine allowlist and comparison route/module, and OCR-specific frontend option/action/styles. No changes to preprocessing, structure/relation logic, datasets, weights, training, existing engine implementations, editor or exports. Leave the separate production checkout and other running services untouched. Guard updates against before hashes; retain backups and a patch.

Tests: pre-existing suite baseline; RED/GREEN API and adapter tests; frozen-hash rejection; crop pixels/coordinates; empty detections; identical comparison input and per-engine errors; read-only sessions; process-group cleanup; actual GPU/backend and browser smoke on fixed existing public/held-out inputs. Record whether failures are integration, preprocessing, detection/crop, ordering, recognition or GT/format issues. Suggest improvements, do not tune them into this change.
