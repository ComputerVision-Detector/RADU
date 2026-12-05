# RADU raw dataset cleanup — 2026-12-05

Removed these local directories from `data/raw/radu/` because they were not registered in `configs/radu_datasets.json` or used by the current training pipeline:

- `cghd`
- `cisol`
- `fc_detection`
- `flowvqa`
- `hasyv2`
- `mathwriting_plus`
- `pares`
- `scitsr`
- `sketikz`

The cleanup removed approximately 40 GB of local source data. The remaining raw directory contains the 20 datasets registered in the RADU dataset configuration.

Raw datasets are excluded from Git by `.gitignore`, so their file deletion is local housekeeping and cannot itself be represented as Git file deletions. This note records the cleanup in the repository. The source datasets can be reacquired if they are selected for future work.
