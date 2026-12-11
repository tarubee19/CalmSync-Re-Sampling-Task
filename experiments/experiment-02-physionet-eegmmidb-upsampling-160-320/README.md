# Experiment 2: original CalmSync features at 160 Hz versus digitally upsampled 320 Hz

**Research question:** How do the original CalmSync EEG features change when native 160 Hz EEG recordings are digitally upsampled to 320 Hz?

Feature-level study on PhysioNet EEGMMIDB (eyes-closed baseline, Fp1 and Fp2, 109 participants). One analysis track, original CalmSync feature definitions and frequency ranges, no model training. The 320 Hz signal is an interpolated copy of the 160 Hz recording, not a 320 Hz acquisition. Independent of Experiment 1: no Experiment 1 result is read or modified; only its validated feature code (`calmsync_sr`) is imported.

Full write-up: [`results/reports/final_report.md`](results/reports/final_report.md).

## Headline

| | |
|---|---|
| Participants / recordings / paired windows | 109 / 109 / 2,616 |
| Stable | 32 of 34 computable features (Hjorth complexity only narrowly) |
| Changed | wavelet entropy (about -26 %), Hjorth complexity in the sensitivity analysis (about +4 %) |
| Unavailable | res_theta, rTR_theta, rTR_alpha (no post-task rest) |

## Layout

| Path | Content |
|---|---|
| `config/experiment.yaml` | the single configuration (dataset, filters, upsampling, windows, bands, thresholds, seeds) |
| `data_manifest/recordings_manifest.csv` | one row per recording: checksum, header facts, QC counts, status and reason |
| `src/upsampling_sr/` | EDF reader, paired pipeline, metrics, figures, report builder |
| `results/csv/` | window features, paired table, feature-wise metrics, sensitivity, Haar mapping, filter response |
| `results/figures/` | figures 1 to 8 |
| `results/reports/` | final report and test results |
| `notebooks/run_on_colab.ipynb` | the run used for the real data (the sandbox could not reach PhysioNet) |
| `tests/` | 21 automated tests |
| `docs/feature_definitions.md` | feature reference |

## Reproduce

```bash
pip install numpy scipy pandas pyyaml pywavelets matplotlib pytest
export PYTHONPATH=src:../../src          # ../../src holds calmsync_sr (Experiment 1 code, unchanged)
python -m upsampling_sr.run extract      # downloads R02 for S001..S109 into data_raw/ (about 140 MB), verifies SHA-256
python -m upsampling_sr.run analyze      # metrics, sensitivity, figures
python -m upsampling_sr.report           # rebuilds results/reports/final_report.md
cd tests && python -m pytest -q          # offline, synthetic data
```

`python -m upsampling_sr.run extract --n-participants 10` runs a pilot. Raw EDF files stay out of Git (`data_raw/`). The window table committed here was produced on Google Colab and rounded to 6 significant digits when transferred; re-running `analyze` on it reproduces the Colab metrics to within 3e-5.

## Tests (`results/reports/test_results.txt`)

1. the 160 Hz reference is unchanged; 2. the 320 Hz signal has exactly twice the samples, preserves amplitude and has no spectral image above 80 Hz; 3. window boundaries coincide in physical time; 4. no participant or recording is lost silently (manifest covers every request, missing Fp1 stops with an error); 5. frequency axes and Haar level ranges are physical; 6. outputs are finite, flagged, or NaN when unavailable; 7. metrics match known values; 8. a re-run reproduces the features and bootstrap exactly.
