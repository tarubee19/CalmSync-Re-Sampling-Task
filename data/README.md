# Data

* `raw/ds004148/` — pilot files exactly as obtained and verified (BIDS layout). The notebook clears
  write permission bits, but Google Drive does not enforce them: do not edit, move or overwrite these
  files. Every phase re-verifies them against `configs/pilot_manifest_v1.0.1.csv` before use.
* `external/` — reserved. The OpenNeuro metadata mirror is cloned to Colab local disk
  (`/content/scratch/ds004148_metadata_1.0.1`) because Drive cannot store its symlinks.
* `interim/` — intermediate files from later phases.

All of `data/` is excluded from version control.
