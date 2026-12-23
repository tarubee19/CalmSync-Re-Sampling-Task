# Experiment 5: rate-independent spectrum inputs for calibrated Focus prediction

## 1. Idea and setup

Raw EEG samples change meaning when the sampling rate changes (the same number of samples covers a different time span). Here each 4 s window is summarised as a log power spectrum in fixed 1–30 Hz bins (1 Hz wide, Welch with 1 s segments), which is measured in Hz and so should look alike at 160, 100, 80 and 320 Hz. The model also sees the same spectrum minus the participant's own resting (calibration) spectrum, as in Experiment 4. Data, windows, Focus labels, the 45 / 10 / 9 participant split, the training recipe and the rates are Experiment 3's, unchanged. Only the model input differs. Models are trained at 160 Hz only and run frozen at the other rates.

- Variants: `spectrum` (all 120 numbers), and `pcaK` (top K principal components of the standardised input, fitted on 160 Hz training windows only).
- Data checks: rebuilt windows reproduce Experiment 3's stored features (max relative difference 1.2e-07).
- The input is a spectrum of the raw EEG. The eight Focus features and the labels are never inputs, but the spectrum does contain what the formula uses, so the model must still learn the formula from it.

## 2. How much do the Focus features change with the sampling rate? (no model)

Validation windows; each window is resampled from 160 Hz, the eight Focus features are recomputed at the new rate and compared with the 160 Hz values. Median relative change in percent, resampler = Experiment 3's default:

**Table 1. How much each Focus feature changes when the same window is resampled (median change in percent; no model involved).**

| feature | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|
| EI | 0.00 | 0.01 | 0.01 |
| MWI | 0.01 | 0.02 | 0.02 |
| TBR | 0.01 | 0.01 | 0.01 |
| alpha | 0.02 | 0.03 | 0.03 |
| beta | 0.02 | 0.03 | 0.03 |
| spectral_entropy | 0.28 | 1.41 | 0.01 |
| theta | 0.01 | 0.03 | 0.04 |
| wavelet_entropy | 15.74 | 22.73 | 28.14 |

*What this means, in simple terms:*

- Six of the eight features (EI, MWI, TBR, alpha, beta, theta) change by 0.04 % or less, so the sampling rate hardly touches them.
- Spectral entropy changes a little (up to 1.4 % at 80 Hz).
- **Wavelet entropy changes by 16 to 28 %.** Its four wavelet levels cover different frequencies at each sampling rate, so it is the one feature that is not rate-safe.



The Focus formula applied to these recomputed features (participant's own 160 Hz baseline) gives the Focus change that resampling alone causes, before any model:

**Table 2. Focus change caused by resampling alone (the formula applied to the recomputed features, 572 validation windows).**

| rate | windows | MAE_vs_160_focus | mean_shift | p90_abs_change | pearson_vs_160_focus |
|---|---|---|---|---|---|
| 100 | 572 | 4.02 | 2.77 | 9.56 | 0.99 |
| 80 | 572 | 5.88 | 3.82 | 13.80 | 0.97 |
| 320 | 572 | 5.10 | -4.94 | 10.57 | 0.99 |

*What this means, in simple terms:*

- Just changing the sampling rate shifts the Focus score by about 4 to 6 points on average, with no model involved.
- The shift is mainly from wavelet entropy (Table 1).
- So part of the error seen at other rates in Experiment 4 comes from the formula itself, not only from the models. This is a likely explanation, not a directly tested one.



## 3. Which resampling method disturbs Focus least?

Focus MAE versus the 160 Hz formula Focus, per resampling method and rate (lower is better):

**Table 3. Focus change for four resampling methods (MAE versus the 160 Hz score, lower is better).**

| method | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|
| exp3_default | 4.02 | 5.88 | 5.10 |
| fft | 4.07 | 6.00 | 5.08 |
| polyphase_kaiser | 4.03 | 5.89 | 5.13 |
| sharp_polyphase | 4.01 | 5.79 | 5.10 |

*What this means, in simple terms:*

- All four methods give nearly the same result (within about 0.2 Focus points at every rate).
- So the choice of resampling filter is not the problem. The loss comes from how the feature is defined, not from the filter.



Methods: `exp3_default` = the anti-aliased filter used in Experiments 3 and 4; `polyphase_kaiser` = scipy default polyphase; `fft` = Fourier resampling; `sharp_polyphase` = long filter with cut-off at 95 % of the lower Nyquist. All are applied to the 4 s window.


## 4. Validation (160 Hz; the only basis for selection)

**Table 4. Validation results at 160 Hz (the only basis for choosing a model; 3 seeds each).**

| variant | lr | seeds | inputs | parameters | mean_val_MAE | sd_val_MAE | mean_val_Pearson | mean_val_R2 |
|---|---|---|---|---|---|---|---|---|
| spectrum | 0.0003 | 3 | 120 | 9857 | 9.193 | 0.107 | 0.908 | 0.820 |
| pca12 | 0.0003 | 3 | 12 | 2945 | 12.564 | 0.177 | 0.856 | 0.675 |
| pca6 | 0.0003 | 3 | 6 | 2561 | 13.263 | 0.142 | 0.835 | 0.634 |

*What this means, in simple terms:*

- The full spectrum is best (validation MAE 9.19, correlation 0.91).
- Shrinking it with PCA to 12 or 6 numbers is clearly worse (12.56 and 13.26).
- For comparison, the Experiment 4 raw-EEG models had validation MAE 13.8 to 14.9.



Selected on validation only: **spectrum** (mean validation MAE 9.19).

## 5. Test: frozen 160 Hz models at four sampling rates (9 participants, descriptive)

**Table 5. Test results of models trained at 160 Hz and run unchanged at four sampling rates (9 test participants).**

| model | MAE 160 Hz | MAE 100 Hz | MAE 80 Hz | MAE 320 Hz | mean change vs 160 |
|---|---|---|---|---|---|
| B2 EEGNet | 13.19 | 14.45 | 16.03 | 19.11 | 3.34 |
| B2 LSTM1 | 12.02 | 14.96 | 16.91 | 16.86 | 4.22 |
| B2 LSTM2 | 13.42 | 15.94 | 17.59 | 18.15 | 3.81 |
| B2 ShallowFBCSPNet | 11.28 | 14.53 | 16.27 | 18.01 | 4.99 |
| Spectrum pca12 | 16.25 | 16.25 | 16.25 | 16.25 | 0.00 |
| Spectrum pca6 | 16.18 | 16.18 | 16.18 | 16.18 | 0.00 |
| Spectrum spectrum | 13.92 | 13.92 | 13.92 | 13.92 | 0.00 |

*What this means, in simple terms:*

- The spectrum model gives the same error at all four rates (13.92), while the raw-EEG models of Experiment 4 get worse at other rates (for example ShallowFBCSPNet 11.28 at 160 Hz to 18.01 at 320 Hz).
- At 160 Hz the spectrum model is not better than the Experiment 4 models on test (13.92 against 11.28 to 13.42).
- So this input solves the sampling-rate problem for the model, but did not by itself lower the 160 Hz error.



The spectrum model's MAE differs between rates only in the third decimal (13.9237 at 160 Hz, 13.9249 at 100 Hz, 13.9247 at 80 Hz, 13.9236 at 320 Hz). Rows starting `Spectrum` are this experiment; rows starting `B2` are Experiment 4's calibrated raw-EEG models.


Paired participant-bootstrap difference in test MAE (selected spectrum model minus the Experiment 4 model; negative = spectrum better):

**Table 6. Paired difference in test MAE, spectrum model minus each Experiment 4 model, with a 95 % interval from resampling participants (negative = spectrum better).**

| vs | rate | diff | ci_low | ci_high |
|---|---|---|---|---|
| B2 LSTM1 | 160 | +1.90 | -1.92 | +6.12 |
| B2 LSTM1 | 100 | -1.04 | -3.23 | +0.83 |
| B2 LSTM1 | 80 | -2.98 | -5.50 | -0.57 |
| B2 LSTM1 | 320 | -2.93 | -10.88 | +5.03 |
| B2 ShallowFBCSPNet | 160 | +2.64 | -1.60 | +7.32 |
| B2 ShallowFBCSPNet | 100 | -0.60 | -4.37 | +2.99 |
| B2 ShallowFBCSPNet | 80 | -2.35 | -7.35 | +2.16 |
| B2 ShallowFBCSPNet | 320 | -4.08 | -12.55 | +3.63 |
| B2 EEGNet | 160 | +0.74 | -1.16 | +2.58 |
| B2 EEGNet | 100 | -0.52 | -3.03 | +1.79 |
| B2 EEGNet | 80 | -2.10 | -4.86 | +0.49 |
| B2 EEGNet | 320 | -5.18 | -11.96 | +0.08 |
| B2 LSTM2 | 160 | +0.51 | -1.71 | +2.51 |
| B2 LSTM2 | 100 | -2.02 | -3.67 | -0.44 |
| B2 LSTM2 | 80 | -3.66 | -5.27 | -2.11 |
| B2 LSTM2 | 320 | -4.22 | -9.76 | +0.93 |

*What this means, in simple terms:*

- At 160 Hz the spectrum model is 0.5 to 2.6 points worse, and every interval includes 0, so there is no reliable difference.
- At 100, 80 and 320 Hz it is 0.5 to 5.2 points better in most rows, and a few are reliable (LSTM1 at 80 Hz, LSTM2 at 100 and 80 Hz).
- With only 9 test participants the intervals are wide, so these are hints rather than proof.



## 6. Limitations

- Only 9 test participants; intervals are wide and the test set was used once, after selection.
- The spectrum contains the information the Focus formula uses, so success here shows rate-robustness of this representation, not independent evidence about focus.
- Focus is a formula-derived label from the same kind of resting recording used for calibration.
- Training was at 160 Hz only; training with several rates (augmentation) was not tried.
- Diagnostic features were recomputed on 4 s windows that were resampled individually; Experiments 3 and 4 resampled whole recordings, so edge effects can differ slightly.
- PhysioNet motor-task recordings, not CalmSync hardware; a short calibration was not tested.
