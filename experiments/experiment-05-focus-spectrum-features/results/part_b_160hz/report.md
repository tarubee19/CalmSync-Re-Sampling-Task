# Experiment 5, Part B: which inputs give the lowest Focus error at 160 Hz?

## 1. What and why

Following the mentor's advice, the model is given features instead of raw EEG samples, and several ways of picking or compressing features are tried (PCA was only an example). Everything here is trained, selected and tested at **160 Hz only**, with the participant's own resting recording as calibration, on the same 45 / 10 / 9 participant split and Focus labels. Other sampling rates are not used in this part. The goal is a lower 160 Hz MAE and a clearer picture of which information the Focus score depends on.

Each model is a small network (same recipe as Part A). Selection uses validation MAE averaged over 3 seeds, and only among the groups `feature` and `reduce`.

## 2. Validation results (the only basis for selection)

**Table 1. Validation results for all 18 input variants (160 Hz, 3 seeds each; the only basis for selection).**

| variant | group | inputs | lr | mean_val_MAE | sd_val_MAE | change_vs_spectrum | mean_val_Pearson | mean_val_R2 | why we tried it |
|---|---|---|---|---|---|---|---|---|---|
| spectrum | feature | 120 | 0.0003 | 9.193 | 0.107 | 0.000 | 0.908 | 0.820 | Reference: log power in 1 Hz bins 1-30 Hz for both channels, plus the same minus the person's resting spectrum |
| bands | feature | 16 | 0.001 | 9.937 | 0.143 | 0.744 | 0.899 | 0.796 | Focus is built from band powers, so give only delta/theta/alpha/beta/low beta/high beta/gamma power and RMS (8 numbers per window) |
| bands_entropy | feature | 20 | 0.001 | 9.908 | 0.173 | 0.716 | 0.901 | 0.785 | Band powers plus the two entropy measures the formula also uses (spectral and wavelet entropy) |
| spectrum_all | feature | 140 | 0.0003 | 9.643 | 0.143 | 0.451 | 0.898 | 0.800 | Everything: spectrum bins, band powers and entropies |
| formula8_upper_bound | upper_bound | 8 | 0.0003 | 0.272 | 0.017 | -8.921 | 1.000 | 1.000 | The formula's own eight robust-z inputs. Focus is an exact function of these, so this is an upper bound, not a result |
| spectrum+pca12 | reduce | 12 | 0.0003 | 12.564 | 0.177 | 3.371 | 0.856 | 0.675 | PCA, 12 components: keeps directions of largest variance (not necessarily those that matter for Focus) |
| spectrum+pca24 | reduce | 24 | 0.001 | 10.056 | 0.140 | 0.864 | 0.896 | 0.790 | PCA, 24 components: tests whether more components recover what 12 lose |
| spectrum+pca40 | reduce | 40 | 0.0003 | 9.472 | 0.093 | 0.279 | 0.900 | 0.804 | PCA, 40 components |
| spectrum+pls8 | reduce | 8 | 0.001 | 9.869 | 0.120 | 0.676 | 0.894 | 0.789 | Partial least squares, 8 components: directions chosen to predict Focus on the training data, not just to have large variance |
| spectrum+pls16 | reduce | 16 | 0.0003 | 9.624 | 0.095 | 0.431 | 0.894 | 0.796 | Partial least squares, 16 components |
| spectrum+sel20 | reduce | 20 | 0.001 | 16.289 | 0.122 | 7.096 | 0.619 | 0.236 | Keep the 20 inputs most correlated with Focus on the training data |
| spectrum+sel40 | reduce | 40 | 0.001 | 15.744 | 0.085 | 6.551 | 0.661 | 0.324 | Keep the 40 inputs most correlated with Focus on the training data |
| abl_no_calibration | ablation | 60 | 0.0003 | 21.733 | 0.609 | 12.540 | 0.387 | 0.034 | Remove the resting-spectrum subtraction (spectrum only): how much does calibration matter? |
| abl_calibration_only | ablation | 60 | 0.001 | 12.112 | 0.102 | 2.920 | 0.861 | 0.688 | Keep only the difference from the resting spectrum |
| abl_fp1_only | ablation | 60 | 0.0003 | 11.530 | 0.215 | 2.337 | 0.849 | 0.703 | Fp1 channel only |
| abl_fp2_only | ablation | 60 | 0.0003 | 9.064 | 0.116 | -0.129 | 0.913 | 0.823 | Fp2 channel only |
| abl_below_20hz | ablation | 80 | 0.0003 | 11.269 | 0.183 | 2.076 | 0.865 | 0.725 | Remove 21-30 Hz (high beta) |
| abl_no_delta | ablation | 108 | 0.0003 | 10.520 | 0.078 | 1.328 | 0.883 | 0.764 | Remove 1-3 Hz (delta) |

*What this means, in simple terms:*

- Full spectrum (9.19) is the best on validation. Band powers (9.94), band powers + entropies (9.91) and PLS or PCA with enough components (9.5 to 10.1) are close behind.
- PCA with only 12 components is much worse (12.56): the biggest-variance directions are not the ones that matter for Focus.
- Choosing the inputs most correlated with Focus was worst (15.7 to 16.3), probably because neighbouring frequency bins are near-copies of each other.
- The formula's own 8 inputs give 0.27. That only shows the label is an exact function of them, so it is an upper bound, not a result.


Selected on validation only: **spectrum** (mean validation MAE 9.19). `formula8_upper_bound` gives the model the formula's own eight inputs. Focus is an exact function of them, so a low error there only shows that the formula can be relearned, not that focus was predicted from EEG. It is never a candidate.

### What does the 160 Hz error depend on?

Each row removes one piece of the full spectrum input. A larger increase in MAE means that piece mattered more (validation only, so differences below about the seed spread are not meaningful).

**Table 2. Ablations: how much the validation error rises when one piece of information is removed.**

| variant | mean_val_MAE | change_vs_spectrum |
|---|---|---|
| abl_no_calibration | 21.733 | 12.540 |
| abl_calibration_only | 12.112 | 2.920 |
| abl_fp1_only | 11.530 | 2.337 |
| abl_fp2_only | 9.064 | -0.129 |
| abl_below_20hz | 11.269 | 2.076 |
| abl_no_delta | 10.520 | 1.328 |

*What this means, in simple terms:*

- **Calibration is the most important information:** removing it raises MAE from 9.2 to 21.7.
- Removing 21 to 30 Hz costs about 2.1 points and removing delta (1 to 3 Hz) about 1.3.
- Fp2 alone is as good as both channels (-0.1), while Fp1 alone is 2.3 worse.


## 3. Test (160 Hz, 9 participants, one frozen model per variant, descriptive only)

**Table 3. Test results at 160 Hz (9 participants, one frozen model per variant, descriptive only). The last four rows are Experiment 4's raw-EEG models.**

| variant | MAE | RMSE | Pearson | participant_MAE_mean |
|---|---|---|---|---|
| spectrum | 13.924 | 18.468 | 0.823 | 13.195 |
| bands | 13.314 | 18.066 | 0.852 | 12.786 |
| bands_entropy | 9.894 | 12.778 | 0.915 | 9.506 |
| spectrum_all | 13.145 | 17.668 | 0.848 | 12.514 |
| formula8_upper_bound | 0.318 | 0.436 | 1.000 | 0.306 |
| spectrum+pca12 | 16.250 | 22.766 | 0.736 | 15.488 |
| spectrum+pca24 | 14.010 | 18.845 | 0.817 | 13.419 |
| spectrum+pca40 | 13.828 | 17.797 | 0.846 | 13.356 |
| spectrum+pls8 | 13.153 | 17.689 | 0.842 | 12.445 |
| spectrum+pls16 | 12.667 | 16.894 | 0.859 | 12.151 |
| spectrum+sel20 | 17.388 | 24.110 | 0.729 | 16.452 |
| spectrum+sel40 | 18.285 | 24.587 | 0.742 | 17.066 |
| constant_median | 24.220 | 28.480 | – | – |
| B2 LSTM1 | 12.021 | 15.346 | 0.839 | – |
| B2 ShallowFBCSPNet | 11.282 | 14.998 | 0.851 | – |
| B2 EEGNet | 13.187 | 18.068 | 0.783 | – |
| B2 LSTM2 | 13.418 | 17.189 | 0.810 | – |

*What this means, in simple terms:*

- The model chosen on validation (spectrum, 13.92) is not better than Experiment 4's models (11.3 to 13.4).
- Band powers + entropies scored best on test (9.89), but it was not chosen by validation and was seen only after the test run. It is a lead that Part C re-checks, not a result.
- All variants are far better than a constant guess (24.22).


The last four rows are the raw-EEG models of Experiment 4 at 160 Hz, copied from its saved results for comparison.

## 4. Per-participant error: why can test differ from validation?

Mean absolute error per participant for the selected `spectrum` model (columns are participant ids; each participant belongs to either validation or test):

**Table 4. Mean absolute error per participant for the selected spectrum model (each participant is in either validation or test).**

| model / split | S005 | S029 | S033 | S038 | S040 | S041 | S042 | S047 | S050 | S051 | S058 | S063 | S072 | S074 | S080 | S084 | S098 | S101 | S107 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spectrum (val) | 14.3 | 7.5 | 9.9 | – | – | 9.3 | – | – | 7.7 | – | – | 11.2 | 8.2 | 6.7 | – | – | 8.3 | 9.8 | – |
| spectrum (test) | – | – | – | 9.5 | 7.4 | – | 11.0 | 13.1 | – | 28.6 | 18.8 | – | – | – | 9.2 | 12.5 | – | – | 8.6 |

*What this means, in simple terms:*

- Two test participants, S051 (28.6) and S058 (18.8), have errors far above every validation participant.
- These two people explain much of the gap between validation (9.2) and test (13.9), so the gap is partly about who was in the test set.


With only 10 validation and 9 test participants, a few people can move the average a lot. Two test participants (S051 at 28.6 and S058 at 18.8) have errors well above every validation participant, and they account for much of the validation-to-test gap of the `spectrum` model.

## 5. Limitations

- Focus is formula-derived, and the calibration recording is the same kind of recording that defines the labels, so low error does not prove the model measures real attention.
- Only 10 validation and 9 test participants. Differences of a point or less are not reliable.
- PCA, PLS and correlation selection were each tried at a few sizes, not tuned exhaustively. Selection by correlation uses training labels only.
- The `formula8_upper_bound` and ablation rows are diagnostics. Ablations are not evaluated on the test set.
- PhysioNet 160 Hz data is a stand-in for the CalmSync band, and a short real calibration was not tested.

Sanity check: the formula applied to the rebuilt features and each participant's resting baseline gives Focus within MAE 0.000 of the stored validation labels, so the `formula8_upper_bound` inputs really do determine the label.
