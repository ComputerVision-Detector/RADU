# Independent code review and fixes

A fresh read-only reviewer inspected the before/after bundle against the requested scope. Three P2 issues were found and fixed without changes to model weights or unrelated processing:

1. Comparison availability was calculated while analysis was busy and not refreshed after completion. Actual Chrome reproduced the disabled button. A scoped availability helper now runs on render and completion of analysis/relation analysis; the browser check now passes.
2. A v6 baseline comparison retained its globally cached GPU model while LoRA workers ran. Two resource-lifecycle tests reproduced normal and failed-baseline retention. The new comparison path releases the v6 baseline in finally before LoRA; both tests now pass. Ordinary v6 engine caching is unchanged. An actual OOM was not artificially induced.
3. Comparison did not show the production recognizer's generation-length-limit metadata. The browser response fixture reproduced missing warnings. The affected engine panel and comparison status now show the known limit. Model output and decoding settings are unchanged.

Original added tests: RED 11 failures → GREEN 11 passes. Resource fixes: RED 2 failures among 13 → GREEN 13 passes. Browser: RED 2 failures among 10 → GREEN 10 passes. The same old-engine/default, read-only document, identical-pixel, cancellation and confidence checks pass.

Remaining limitations concern model/GT/crop/structure quality, independent evaluation coverage and existing dependency failures, documented in REPORT.md. No additional model tuning or postprocessing was used to hide them.
