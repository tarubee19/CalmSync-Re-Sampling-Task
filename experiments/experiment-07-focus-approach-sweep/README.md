# Experiment 7: trying different approaches to lower the Focus error at 160 Hz

**Status: code and tests are done; the results have not been generated yet.**

Goal: at 160 Hz, predict the Focus score (0 to 100) from EEG with as little error as possible, then see how the same frozen models
behave when the signal comes from another sampling rate. Data, windows, labels, split and preprocessing are exactly those of Experiments 3 to 6.

## Approaches

| Label | Approach | What it tests |
|---|---|---|
| B | **Exact feature layer.** The eight Focus features computed from the raw 160 Hz window in torch (Welch spectrum, band powers, spectral and wavelet entropy), followed by the fixed Focus formula. | The raw EEG to features to formula route. It reproduces the numpy features, so it is the 160 Hz reference and it can be trained through. |
| A | **Learnable filter bank.** Three band-pass filters (theta, alpha, beta) with learned lower and upper edges, started at wrong edges. Band power is the variance that passes the filter; entropies and the formula stay fixed. | Can the model find the formula's bands from the EEG alone? |
| D | **Calibration-aware network.** Input is the window's log-spectrum minus the person's resting log-spectrum (plus the resting spectrum); the network predicts the eight z-scores; the formula weights are fixed. | Does giving the baseline to the network lower the error, compared with running the network on resting windows? |
| C | **Error-source diagnostic** (reuses the Experiment 6 two-stage models). Replace one predicted feature, or the baseline, by its true value and see how much of the error disappears. | Which feature or step causes the error of the two-stage model? |

## Run

`python -m focus_x.run all --raw data_raw --work data_work --results results` (or the Colab notebook in `notebooks/`).
Steps: `check` (torch features against numpy), `train`, `final` (test set, once), `crossrate`, `diagnose`, `report` (writes `results/tables.md`).
Models are selected and early-stopped on the validation participants only. Experiment 3, 5 and 6 result files are hash-checked and never modified.
