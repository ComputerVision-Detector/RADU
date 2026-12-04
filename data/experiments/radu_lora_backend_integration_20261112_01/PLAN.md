# Fixed LoRA optional OCR backend plan

- [x] Read actual server entry points, preserve relevant source and all 600 tracked-file hashes; baseline whole Python suite.
- [x] Add behavior tests and observe RED before feature code.
- [x] Implement isolated fixed-weight LoRA adapter/worker; retain existing engines/defaults.
- [x] Add local-engine comparison API and scoped UI; preserve session contents.
- [x] Run targeted and whole suites; identify pre-existing failures separately.
- [x] Verify real GPU inference, API selection/metadata, comparison and browser interactions on fixed existing inputs.
- [x] Analyze failure causes with existing raw predictions/GT; no training or unrelated corrections.
- [x] Review narrow patch; verify unchanged weights/unrelated tracked files; copy reviewable outputs locally.

Implementation uses the canonical server checkout /home/user/Desktop/RADU, with an isolated before/after patch bundle in this experiment directory. The stale, extensively modified Mac source checkout is not overwritten. No worktree/branch/default or package changes are needed.
