# Experiment 4: calibrated (B2) comparison of EEG models for CalmSync Focus

This report covers only the calibrated setting, which matches the product: the band records a short calm resting calibration, and every later 4 s window is scored against it. Uncalibrated results are kept in `report.md` and are not discussed here. All numbers are generated from the CSV/JSON files in this folder.

## 1. Setup

- Data, preprocessing, QC, windows (4 s, 2 s step, 640 samples at 160 Hz), formula-derived Focus labels and the participant-wise split (45 train / 10 validation / 9 test) are Experiment 3's and unchanged. Inputs are raw Fp1/Fp2 only; the eight Focus features are never inputs.
- Calibration: for each participant the clean eyes-open resting recording (R01; median 18, range 10 to 27 clean windows) is processed with the same pipeline. During training 8 random resting windows per participant are embedded and averaged each step; at evaluation all clean resting windows are used. No labels or features are used from the calibration.
- B2 model: one shared trunk (the published network, or an Experiment 3 LSTM body) maps a window to an 8-number embedding. The head sees [task embedding, task embedding minus mean calibration embedding] and outputs Focus 0 to 100 (100*sigmoid). The same trunk and weights embed the task and calibration windows.
- Trunks: EEGNet, ShallowFBCSPNet (Braindecode, length-agnostic final layer), Deep4Net (supplementary 160 Hz benchmark), LSTM1 (2 layers x 64 units) and LSTM2 (1 layer x 32 units) with the Experiment 3 sizes, as the calibrated LSTM baselines.
- Training recipe is Experiment 3's (Adam, weight decay 0.0001, Huber delta 5.0, batch 128, at most 80 epochs, patience 12, early stopping on validation MAE). Only the learning rate was tuned, over [0.001, 0.0003, 0.0001]. Three seeds were run at each architecture's best learning rate.
- Data checks: rebuilt windows reproduce the stored features (max relative difference 1.2e-07); resting window counts and medians match Experiment 3 for all 64 participants.

## 2. Validation (160 Hz; the only basis for selection)

| arch | lr | seeds | parameters | mean_val_MAE | sd_val_MAE | mean_val_RMSE | mean_val_Pearson | mean_val_R2 | cross_rate_eligible |
|---|---|---|---|---|---|---|---|---|---|
| LSTM1 | 0.001 | 3 | 52009 | 13.778 | 0.661 | 17.866 | 0.781 | 0.587 | True |
| ShallowFBCSPNet | 0.001 | 3 | 4937 | 14.109 | 0.957 | 18.723 | 0.749 | 0.546 | True |
| EEGNet | 0.000 | 3 | 1561 | 14.773 | 0.280 | 18.979 | 0.755 | 0.536 | True |
| LSTM2 | 0.001 | 3 | 5417 | 14.928 | 0.248 | 19.560 | 0.729 | 0.508 | True |
| Deep4Net | 0.001 | 3 | 266672 | 15.731 | 0.806 | 20.196 | 0.716 | 0.474 | False |


Mean and standard deviation are over seeds. Per-run values: `validation_all_runs.csv`.


Reference for the improvement rule: B2 LSTM1 (mean validation MAE 13.78), the better calibrated LSTM. A model counts as a meaningful improvement only if its mean validation MAE is at least 1.0 lower, the 95% participant-bootstrap interval of the paired MAE difference (primary seed) excludes zero in its favour, and Pearson is not lower.

| arch | MAE_diff_vs_ref | ci_low | ci_high | meaningful |
|---|---|---|---|---|
| LSTM1 | +0.00 | +0.00 | +0.00 | False |
| ShallowFBCSPNet | +2.34 | -1.86 | +7.55 | False |
| EEGNet | +1.89 | -0.53 | +4.78 | False |
| LSTM2 | +1.82 | -0.50 | +4.81 | False |
| Deep4Net | +1.81 | -0.34 | +4.17 | False |


**Selected for the cross-rate experiment** (lowest mean validation MAE among models that can process every rate): B2 LSTM1 (lr 0.001, mean validation MAE 13.78). Selection used validation results only.

## 3. Test: frozen 160 Hz checkpoints at four sampling rates

The primary-seed checkpoint of each architecture (its learning rate chosen on validation) was evaluated once on the 9 test participants at 160, 100, 80 and 320 Hz, with no retraining or fine-tuning. The calibration windows are taken from the same recording at the evaluated rate. Labels are the 160 Hz labels at every rate. Test results for all architectures are shown descriptively; the choice above does not depend on them. Deep4Net is evaluated at 160 Hz only.

| model | rate | MAE | RMSE | Pearson | Spearman | R2 | bias | dMAE_vs_160 | mean_abs_pred_change_vs_160 | participant_MAE_mean | participant_MAE_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 LSTM1 | 160 | 12 | 15.3 | 0.839 | 0.832 | 0.656 | -5.63 | 0 | 0 | 12.5 | 3.66 |
| B2 LSTM1 | 100 | 15 | 19.6 | 0.781 | 0.778 | 0.442 | -9.13 | 2.94 | 8.21 | 14.8 | 5.38 |
| B2 LSTM1 | 80 | 16.9 | 22.3 | 0.727 | 0.725 | 0.275 | -10.5 | 4.89 | 11 | 16.4 | 6.42 |
| B2 LSTM1 | 320 | 16.9 | 21.7 | 0.587 | 0.573 | 0.311 | -1.57 | 4.84 | 15.1 | 17.7 | 8.16 |
| B2 ShallowFBCSPNet | 160 | 11.3 | 15 | 0.851 | 0.84 | 0.671 | -5.18 | 0 | 0 | 11.3 | 2.97 |
| B2 ShallowFBCSPNet | 100 | 14.5 | 19.2 | 0.774 | 0.754 | 0.463 | -7.11 | 3.25 | 8.72 | 14 | 4.49 |
| B2 ShallowFBCSPNet | 80 | 16.3 | 21.8 | 0.727 | 0.716 | 0.307 | -8.07 | 4.99 | 11.4 | 15.8 | 5.07 |
| B2 ShallowFBCSPNet | 320 | 18 | 23 | 0.763 | 0.772 | 0.231 | -14.6 | 6.73 | 13.7 | 18.9 | 7.85 |
| B2 EEGNet | 160 | 13.2 | 18.1 | 0.783 | 0.79 | 0.523 | -6.6 | 0 | 0 | 13 | 6.51 |
| B2 EEGNet | 100 | 14.4 | 20.3 | 0.758 | 0.766 | 0.397 | -6.61 | 1.26 | 7.23 | 14 | 7.74 |
| B2 EEGNet | 80 | 16 | 21.9 | 0.735 | 0.733 | 0.299 | -8.04 | 2.84 | 8.78 | 15.5 | 7.69 |
| B2 EEGNet | 320 | 19.1 | 24.5 | 0.565 | 0.542 | 0.126 | -8.91 | 5.92 | 12.5 | 19.1 | 7.29 |
| B2 LSTM2 | 160 | 13.4 | 17.2 | 0.81 | 0.813 | 0.568 | -7.6 | 0 | 0 | 13.5 | 4.62 |
| B2 LSTM2 | 100 | 15.9 | 20.7 | 0.78 | 0.782 | 0.372 | -11.5 | 2.53 | 7.17 | 15.7 | 6.01 |
| B2 LSTM2 | 80 | 17.6 | 22.8 | 0.744 | 0.746 | 0.243 | -12.6 | 4.17 | 9.5 | 17.1 | 6.37 |
| B2 LSTM2 | 320 | 18.1 | 22.4 | 0.598 | 0.579 | 0.266 | -6.9 | 4.73 | 10.6 | 18.3 | 5.71 |
| B2 Deep4Net | 160 | 13.5 | 17.2 | 0.846 | 0.839 | 0.569 | -9.63 | – | – | – | – |


Floor for context: predicting the training median for everyone gives test MAE 24.22 (RMSE 28.48).

## 4. Limitations

- Focus is a formula-derived proxy relative to a personal resting baseline; it is not validated ground truth, and the calibration recording is the same kind of recording that defines the label.
- Nine test participants and one split; ten validation participants, so differences of a few Focus points are within noise (see the paired intervals).
- The data are PhysioNet motor and motor-imagery runs (some include real movement); the product is for seated, still wearers. This has not been tested here.
- The calibration in this dataset is about a minute of eyes-open rest; the model is not validated for shorter or noisier calibrations.
- Only the 160 Hz model was trained; other rates are tested frozen. Kernel sizes are in samples, so their duration changes with rate; 320 Hz is interpolation; 80 Hz cannot represent frequencies above 40 Hz.
- Hyper-parameter search is small (three learning rates); validation-based selection is optimistic for every candidate alike.
