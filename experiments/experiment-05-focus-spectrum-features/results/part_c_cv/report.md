# Experiment 5, Part C: cross-validation over participants (160 Hz only)

## 1. Why this step

In Part B one variant (band powers + entropies) looked much better on the 9 test participants but not on the 10 validation participants. With so few people, one or two unusual participants can decide a comparison. So the 55 train + validation participants were split into 5 groups **by participant**. Each group is predicted by a model that never saw those people, so every variant gets an error for all 55 participants. The 9 test participants play no part in any decision. Calibration is the participant's own resting recording, except in the `_cal` variants, which use only the first few resting windows to mimic a short calibration on the band. Variants marked `_rz` scale each value by the person's own resting median and spread (robust z-score, the formula's own style of baseline) instead of only subtracting the resting average.

## 2. Cross-validated results (sorted by error)

`CV_MAE` is the mean absolute error over all out-of-fold windows. `participant_MAE_mean` averages per person first. `diff_vs_spectrum` is MAE(variant) minus MAE(spectrum) with a 95 % interval from resampling participants (negative = better than the spectrum; an interval that excludes 0 is a reliable difference).

**Table 1. Cross-validated error for every variant (55 people, each predicted by a model that never saw them; sorted by error).**

| variant | participants | CV_MAE | participant_MAE_mean | participant_MAE_sd | worst_participant_MAE | Pearson | diff_vs_spectrum | diff_ci_low | diff_ci_high | why we tried it |
|---|---|---|---|---|---|---|---|---|---|---|
| bands_ext_rz | 55 | 9.23 | 8.85 | 4.00 | 20.36 | 0.91 | -1.04 | -3.18 | 0.93 | bands_ext with the same per-person robust z-score calibration |
| spectrum+pca40 | 55 | 9.55 | 10.12 | 4.07 | 23.70 | 0.90 | -0.72 | -1.51 | -0.09 | Spectrum compressed by PCA (40 components) |
| spectrum_all | 55 | 9.94 | 10.08 | 4.60 | 25.49 | 0.89 | -0.33 | -1.21 | 0.44 | Spectrum + band powers + entropies |
| bands | 55 | 10.27 | 10.27 | 4.76 | 26.05 | 0.89 | -0.00 | -1.37 | 1.19 | Band powers only (16 inputs) |
| spectrum | 55 | 10.27 | 10.54 | 4.58 | 26.69 | 0.89 | – | – | – | Reference from Part A/B: full log spectrum, calibrated |
| bands_entropy_rz | 55 | 10.60 | 9.97 | 4.93 | 27.40 | 0.88 | 0.33 | -1.90 | 2.62 | bands_entropy where the calibration is the formula's own style: each value is scaled by the person's resting median and spread (robust z-score), so the model sees how unusual this window is for this person |
| bands_entropy | 55 | 10.90 | 10.87 | 4.89 | 27.42 | 0.87 | 0.63 | -0.74 | 1.87 | Band powers + the two entropies: the Part B lead on test |
| bands_ext_rz_cal15 | 55 | 10.91 | 10.66 | 4.71 | 23.11 | 0.88 | 0.64 | -1.45 | 2.71 | bands_ext_rz calibrated on only the first 15 resting windows |
| bands_ext | 55 | 10.97 | 10.92 | 4.31 | 23.83 | 0.87 | 0.70 | -0.71 | 2.07 | Band powers + entropies + 14 extra non-formula features (relative powers, Hjorth complexity, coherence, FAA, kurtosis, corrected theta/beta) |
| bands_entropy_cal15 | 55 | 11.10 | 11.51 | 5.09 | 29.85 | 0.88 | 0.83 | -0.76 | 2.28 | bands_entropy with a shorter calibration: first 15 resting windows (about 32 s) |
| spectrum+pls16 | 55 | 11.66 | 11.60 | 4.84 | 25.46 | 0.86 | 1.39 | 0.28 | 2.48 | Spectrum compressed by PLS (directions that predict Focus) |
| bands_ext_cal15 | 55 | 11.66 | 11.62 | 5.21 | 26.74 | 0.86 | 1.39 | -0.52 | 3.19 | bands_ext with the first 15 resting windows |
| spectrum_rz | 55 | 13.40 | 12.17 | 5.93 | 34.26 | 0.80 | 3.13 | 0.68 | 5.58 | Full spectrum with a per-bin z-score against the person's resting spectrum (mean and spread) |
| bands_entropy_cal8 | 55 | 13.84 | 13.18 | 6.68 | 34.49 | 0.79 | 3.57 | 1.16 | 6.09 | bands_entropy with a very short calibration: first 8 resting windows (about 18 s) |
| constant_median | 55 | 26.43 | 24.59 | 7.49 | 46.45 | – | – | – | – | Always guess the training median (floor for comparison) |

*What this means, in simple terms:*

- The Part B lead (band powers + entropies, 10.90) is **not** better than the full spectrum (10.27), so its good test number was probably luck.
- **Scaling each value by the person's own resting median and spread (`_rz`) helped most:** `bands_ext_rz` has the lowest error (9.23), the lowest per-person average (8.85) and the best worst-case person (20.4 against 26.7). The interval against the spectrum still includes 0, so it is a strong hint, not proof.
- PCA with 40 components is the one variant reliably better than the spectrum (interval excludes 0). PLS was reliably worse here.
- Per-bin scaling of the full spectrum hurt (13.40), because it scales 120 noisy numbers separately.


Lowest cross-validated MAE: **bands_ext_rz** (9.23).

## 3. Does a short calibration hurt?

**Table 2. Effect of a shorter calibration (cross-validated MAE).**

| Variant | Whole resting recording | First 15 windows (about 32 s) | First 8 windows (about 18 s) |
|---|---|---|---|
| bands_entropy | 10.90 | 11.10 | 13.84 |
| bands_ext | 10.97 | 11.66 | – |
| bands_ext_rz | 9.23 | 10.91 | – |

*What this means, in simple terms:*

- Using only the first 15 resting windows (about 32 s) costs about 1.7 points for the best variant (9.23 to 10.91).
- Using only 8 windows (about 18 s) costs about 3 points (10.90 to 13.84) and is reliably worse.
- The real band needs a resting recording of at least about 30 s, and longer is better.


## 4. The cross-validation winner on the test participants (seed-averaged, second look at the test set)

Winner: **bands_ext_rz** (learning rate 0.001). Three seeds were trained on the 45 training participants (early stopping on the 10 validation participants), their predictions averaged, and the 9 test participants evaluated. Part B already looked at the test set once, so this is descriptive.

**Table 3. The cross-validation winner on the 9 test participants (average of 3 seeds; the test set has now been seen twice, so this is descriptive).**

| model | MAE | RMSE | Pearson | R2 |
|---|---|---|---|---|
| seed-averaged bands_ext_rz | 8.155 | 10.499 | 0.922 | 0.839 |
| single seed 1 / 2 / 3 | 7.76 / 8.39 / 9.51 | – | – | – |

*What this means, in simple terms:*

- Test MAE is 8.16 with correlation 0.92, better than Experiment 4 (11.3 to 13.4) and the Part B spectrum model (13.9).
- No test participant is above 11.4. In Part B the spectrum model had two people at 28.6 and 18.8.
- Because the test set was seen twice, the cross-validated 9.2 is the more honest estimate.


Per test participant MAE: S038 10.76, S040 5.48, S042 6.19, S047 6.19, S051 7.90, S058 11.35, S080 6.78, S084 8.59, S107 10.89. No test participant is above 11.4. In Part B the full-spectrum model had S051 at 28.6 and S058 at 18.8.

## 5. Interpretation in simple terms

1. **The Part B lead was not confirmed.** Band powers + entropies has a cross-validated MAE of 10.90, slightly worse than the full spectrum (10.27), and the difference is within noise. Its good test number (9.89) was probably the luck of which 9 people were tested.
2. **The most useful change was scaling by the person's own resting spread (`_rz`).** `bands_ext_rz` has the lowest MAE (9.23), the lowest participant average (8.85) and the lowest worst-case person (20.4, against 26.7 for the spectrum). Compared with the same features without it (`bands_ext`, 10.97) it is 1.7 points better. This fits the main reason for the high error: the Focus formula is relative to each person's resting median and spread, and `_rz` gives the model that information directly. Caution: its interval against the spectrum (-3.2 to +0.9) still includes 0, so with 55 people this is a strong hint, not proof. The same scaling helped `bands_entropy` only slightly (10.90 to 10.60) and hurt the full spectrum (13.40), where scaling 120 noisy bins separately adds noise.
3. **PCA with 40 components is the only reliably better-than-spectrum variant** (9.55, interval -1.5 to -0.1). Compressing to the main directions removes noise for this small dataset. PLS was reliably worse here (+1.4), which disagrees with its validation result in Part B, so the Part B PLS result should not be trusted.
4. **A short calibration costs error.** Using only the first 15 resting windows (about 32 s) adds about 1.7 points (9.23 to 10.91), and 8 windows (about 18 s) adds about 3 points (10.90 to 13.84, interval excludes 0). The real band needs a resting recording of at least about 30 s, and longer is better.
5. **On the test participants** the seed-averaged winner reaches MAE 8.16 (correlation 0.92). That is better than the Experiment 4 raw-EEG models (11.3 to 13.4) and the Part B spectrum model (13.9). It was chosen by cross-validation, not by looking at test, but the test set has now been seen twice, so treat 8.2 as encouraging and the cross-validated 9.2 as the more honest estimate.
6. **What is still high and why.** An error of about 9 remains because the model only receives a rough version of each person's baseline. The formula's own inputs give an error near 0.3. Closing the rest of the gap needs the exact baseline-relative values, which is what the supervisor needs to decide on (whether those inputs are allowed).

## 5b. Is it a scaling problem? (per-person offset and rescale check)

**Table 4. Where the cross-validated error comes from (MAE; the "removed" and "per-person" columns use the true labels, so they are diagnostics, not achievable results).**

| Variant | MAE | Average bias | After one global rescale | If each person's average error were removed | After a per-person rescale | Bias when true Focus < 40 | Bias when 40 to 60 | Bias when > 60 |
|---|---|---|---|---|---|---|---|---|
| bands_ext_rz | 9.23 | -0.22 | 9.36 | 6.88 | 5.86 | +3.9 | -0.6 | -4.8 |
| spectrum | 10.27 | -0.24 | 10.54 | 8.90 | 7.00 | +4.8 | -2.3 | -5.1 |
| spectrum+pca40 | 9.55 | -0.13 | 9.79 | 8.61 | 6.96 | +3.7 | -0.7 | -4.2 |
| bands_ext | 10.97 | -0.62 | 11.31 | 9.27 | 7.10 | +4.5 | -0.6 | -6.5 |

*What this means, in simple terms:*

- The overall 0 to 100 scale is fine: the average bias is about -0.2 and one global rescale does not help.
- About 2.4 of the 9.2 points (best model) come from the model placing some people's baseline too high or too low. This is the baseline problem, and it is per person, not global.
- Predictions are squeezed toward the middle: low-focus windows are over-predicted by about 4 and high-focus windows under-predicted by about 5, which is typical when the inputs are noisy.
- The remaining error (about 6 points) is scatter from short 4-second windows, which a baseline fix does not remove.

## 6. Limitations

- Focus is formula-derived, so low error does not prove the model measures real attention. Calibration uses the same kind of resting recording that defines the labels.
- One fixed fold assignment and one seed per fold. Differences of a few tenths are within noise, and most intervals include 0.
- Learning rates were taken from Part B, not tuned per fold, and the new `_rz` variants used the default 0.001.
- Short-calibration variants use only the first k resting windows for the reference. The Focus labels still use the whole resting recording.
- The test set was looked at twice (Part B and the seed-averaged winner here).
- PhysioNet 160 Hz data is a stand-in for the CalmSync band.
