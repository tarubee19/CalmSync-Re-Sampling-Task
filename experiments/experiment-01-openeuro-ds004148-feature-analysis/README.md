# Experiment 1: OpenNeuro ds004148 Feature Analysis

**Question.** How does each individual EEG feature defined by CalmSync change when 500 Hz EEG is digitally resampled
to 242, 128, 100 and 80 Hz?

**Scope.** Feature-level analysis on a ten-participant pilot. No pretrained model, model prediction or CalmSync score was
evaluated; this is part of the broader objective described in the [main README](../../README.md).

## Contents

| File | Content |
|---|---|
| [`report.md`](report.md) | Full report with the feature comparison table |
| [`dataset.md`](dataset.md) | Dataset characteristics, selection and verification |
| [`methodology.md`](methodology.md) | Preprocessing, resampling and feature computation |
| [`analysis_plan.md`](analysis_plan.md) | Metrics and stability criteria, fixed before the results were seen |
| [`feature_definitions.md`](feature_definitions.md) | Feature definitions, frequency dependence, open definition details |
| [`qc_report.md`](qc_report.md) | Quality control of the Fp1 and Fp2 recordings |
| [`limitations.md`](limitations.md) · [`decisions.md`](decisions.md) | Limitations; design decisions and rationale |
| [`results/feature_comparison.csv`](results/feature_comparison.csv) | All features × rates (original CalmSync definitions) |
| [`results/track_a/`](results/track_a/) | The same table (the folder name is kept from the original run) |
| [`results/validation/`](results/validation/) | Independent re-checks of statistics and reported numbers |
| [`results/runs/`](results/runs/) | Archived, unmodified outputs of the original multi-rate run (analysis CSVs, figures, summary). The run also contains an alternative frequency-restricted analysis that is not part of this experiment and is not used in any report, table or figure here |
| [`figures/`](figures/) · [`notebooks/`](notebooks/) | Final figures; Google Colab notebooks |

The dataset (1.83 GB for the pilot) is not part of the repository (`data/` is git-ignored). A 24 MB window-level file of
the run is kept on Google Drive only.

## Reproducing

Run from the repository root after `pip install -r requirements.txt`.

1. **Tables, figures and validation (no EEG data needed, minutes):**
   `PYTHONPATH=src python -m calmsync_sr.phase4 .` reads the archived run in `results/runs/` and rewrites the tables in
   `results/` and the figures in `figures/`. Pass a run id as a second argument to use another run.
2. **Tests:** `python -m pytest -q tests/` (72 tests, synthetic data, no network).
3. **Rerunning the experiment (Google Colab):** zip the repository, place it at the top of My Drive and run the
   notebooks in `notebooks/` in order (dataset verification and download, QC and preprocessing, multi-rate comparison;
   the last takes about 75 minutes and uses 3.66 GB of retest data on Colab disk). Each notebook unpacks the zip named in
   its first cell and writes to its own `runs/<run_id>/` folder; earlier results are never overwritten. Check the zip name in
   the first cell of each notebook before running. Random seed: `20261208`.
4. The dataset is pinned by release tag and commit, and the pilot by `configs/pilot_manifest_v1.0.1.csv`; file checksums are
   verified on every run.
