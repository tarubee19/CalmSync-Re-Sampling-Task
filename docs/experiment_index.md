# Experiment index

| # | Experiment | Folder |
|---|---|---|
| 1 | CalmSync feature analysis on OpenNeuro ds004148 (500 Hz resampled to 242, 128, 100 and 80 Hz) | [`experiment-01-openeuro-ds004148-feature-analysis`](../experiments/experiment-01-openeuro-ds004148-feature-analysis/) |
| 3 | LSTM Focus prediction trained at 160 Hz, tested at 160, 100, 80 and 320 Hz (PhysioNet EEGMMIDB) | [`experiment-03-focus-lstm-cross-rate`](../experiments/experiment-03-focus-lstm-cross-rate/) |
| 4 | Calibrated Focus prediction: EEGNet, ShallowFBCSPNet, Deep4Net and LSTMs with a resting calibration, tested at 160, 100, 80 and 320 Hz | [`experiment-04-focus-eeg-architectures`](../experiments/experiment-04-focus-eeg-architectures/) |
| 5 | Features instead of raw EEG: rate-independent spectrum inputs, feature and compression comparison (PCA, PLS), ablations, and participant cross-validation (Part C) | [`experiment-05-focus-spectrum-features`](../experiments/experiment-05-focus-spectrum-features/) |

Each experiment lives in `experiments/experiment-NN-<description>/` with its own README, dataset notes, methodology,
report, results and reproduction instructions. Shared code, tests, configs and dependencies stay at the repository level.
