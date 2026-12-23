# Experiment 5: features instead of raw EEG, what information matters, and how low can the 160 Hz error go?

## Summary for readers in a hurry

| Question | Answer |
|---|---|
| What did we try? | Give the model EEG *features* (spectrum, band powers, entropies) instead of raw EEG samples, compare ways of selecting and compressing them, and test how each choice affects the Focus-score error at 160 Hz |
| Best honest result | Cross-validated error **9.2 Focus points** (55 participants), **8.2** on the 9 held-out test participants. Experiment 4 was 11.3 to 13.4 on the same test participants. Guessing the middle scores 24.2 |
| Single most useful finding | **Calibration against the person's own resting recording is the most important information.** Without it the error is more than doubled (9.2 to 21.7). Scaling by the person's resting median and spread helps further |
| Sampling-rate finding | A spectrum-based model gives the same error at 160, 100, 80 and 320 Hz. Most of the Focus formula's own sensitivity to the sampling rate comes from one feature, wavelet entropy |
| Why is the error not lower? | The score is computed by a formula against each person's own baseline. The model only receives a rough version of that baseline and must learn the formula from 45 to 55 people. When given the formula's own inputs the error is 0.3, which only shows the label can be recomputed |
| Decision needed | Whether the formula's own features may be used as model inputs (error near zero, but the model then only copies the formula) |

## 1. Background and objective

**The task.** CalmSync estimates a *Focus score* (0 to 100) from two forehead EEG channels (Fp1, Fp2). In our data the score is *computed by a formula* from eight EEG features, each compared with the person's own resting recording. A model is trained to predict that score from the EEG. Quality is measured by **MAE** (mean absolute error, in Focus points; lower is better). Guessing the middle value every time gives MAE 24.2.

**Starting point (Experiment 4).** Models that read raw EEG samples, helped by a calibration (each prediction also sees that person's resting recording), reached test MAE 11.3 to 13.4 at 160 Hz. Two problems remained: the error was still high, and the same models got worse when given EEG at other sampling rates (100 Hz: 14 to 16, 80 Hz: 16 to 17, 320 Hz: 17 to 19).

**Objective of this experiment.**
1. Train at **160 Hz only** and lower the Focus error by giving the model features instead of raw samples.
2. Compare several ways of building and compressing features (PCA was one candidate among several) and explain the reason for each.
3. Find out which information the error depends on, using the other sampling rates only as a probe for information loss.

## 2. Glossary

| Term | Meaning here |
|---|---|
| Calibration | The model also receives the person's own resting recording (about one minute, eyes open). Values are compared with that person's rest, so the model sees how different a window is from this person's normal. The Focus labels are computed against the same resting recording |
| Spectrum | EEG power at each frequency (1 Hz bins, 1 to 30 Hz), on a log scale, per channel. Measured in Hz, so it means the same at any sampling rate |
| Band power | Total power in a named band: delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 (also low and high beta), gamma 30-45 Hz. The Focus formula is built from these |
| Entropy | How spread out or irregular the signal's energy is. The formula uses two: spectral and wavelet entropy |
| PCA | Keeps the directions in which the inputs vary most. It does not look at the target, so it can keep irrelevant variation and drop relevant variation |
| PLS | Like PCA, but keeps the directions that best predict the target |
| Robust z-score (`_rz`) | Each value is scaled by the person's own resting median and spread, the same style of baseline the Focus formula uses |
| Ablation | Remove one piece of information and measure how much the error rises |
| Upper bound | A deliberately easy test. Giving the model the formula's own inputs lets it relearn the formula, so a near-zero error shows only that the label is a function of those inputs |
| Cross-validation | Participants are split into groups. Each group is predicted by a model that never saw those people, so every participant gets an unbiased error |

## 3. How the experiment was run

- **Unchanged from Experiments 3 and 4:** data (PhysioNet EEGMMIDB, Fp1/Fp2, 160 Hz, 4 s windows), Focus labels, the 45 / 10 / 9 participant split into train / validation / test, the training recipe. Experiment 3 and 4 result files are checked by hash before and after every run.
- **Part A, rate robustness.** Each window becomes a log spectrum (120 numbers, including the difference from the person's resting spectrum). Without any model we also recomputed the eight Focus features after resampling to 100, 80 and 320 Hz and compared four resampling methods.
- **Part B, lower error at 160 Hz.** Eighteen input variants were compared on the 10 validation participants (3 seeds each): feature sets, PCA, PLS, correlation-based selection, ablations, and the formula's own inputs as an upper bound.
- **Part C, confirmation.** Five-fold cross-validation over the 55 train and validation participants (the 9 test participants are not used for any decision), plus three new ideas: extra features that are not formula inputs, the robust z-score calibration, and shorter calibrations.
- **Selection** used validation or cross-validation only. The test set was read by the final steps only (enforced in code).

## 4. Results

### 4.1 Part A: sampling-rate robustness

Test MAE (Focus points, 9 participants). All models are trained at 160 Hz and run unchanged at the other rates.

| Model | Val MAE | Test 160 Hz | Test 100 Hz | Test 80 Hz | Test 320 Hz |
|---|---|---|---|---|---|
| Spectrum input (Experiment 5) | 9.19 | 13.92 | 13.92 | 13.92 | 13.92 |
| Spectrum + PCA 12 | 12.56 | 16.25 | 16.25 | 16.25 | 16.25 |
| Spectrum + PCA 6 | 13.26 | 16.18 | 16.18 | 16.18 | 16.18 |
| ShallowFBCSPNet (Experiment 4, raw EEG) | 14.11 | 11.28 | 14.53 | 16.27 | 18.01 |
| EEGNet (Experiment 4, raw EEG) | 14.77 | 13.19 | 14.45 | 16.03 | 19.11 |

Change of each Focus feature when the same window is resampled (median, percent):

| Feature | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|
| EI, TBR, MWI, alpha, beta, theta | 0.04 or less | 0.04 or less | 0.04 or less |
| Spectral entropy | 0.28 | 1.41 | 0.01 |
| **Wavelet entropy** | **15.7** | **22.7** | **28.1** |
| Resulting Focus change (MAE, points) | 4.0 | 5.9 | 5.1 |

**What this means.**
- The spectrum model is unaffected by the sampling rate: its error differs only in the third decimal.
- Six of the eight Focus features hardly change with the rate. Wavelet entropy does, because its wavelet levels cover different frequencies at each rate. Just resampling shifts the Focus score by 4 to 6 points with no model involved, so part of Experiment 4's drop at other rates comes from the formula itself.
- The four resampling methods differ by less than 0.2 Focus points, so the choice of filter is not the problem.
- On test at 160 Hz the spectrum model is not better than Experiment 4 (13.9 against 11.3 to 13.4), although on validation it is much better. Part B and C explain why.

### 4.2 Part B: lowering the 160 Hz error

| Input variant | Inputs | Val MAE | Test MAE | Reason for trying it |
|---|---|---|---|---|
| Full spectrum (selected on validation) | 120 | 9.19 | 13.92 | Reference |
| Band powers | 16 | 9.94 | 13.31 | The formula is built from band powers |
| Band powers + entropies | 20 | 9.91 | 9.89 | The formula also uses two entropies |
| Spectrum + band powers + entropies | 140 | 9.64 | 13.15 | Everything |
| PCA 12 / 24 / 40 | 12 / 24 / 40 | 12.56 / 10.06 / 9.47 | 16.25 / 14.01 / 13.83 | Keep directions of largest variation |
| PLS 8 / 16 | 8 / 16 | 9.87 / 9.62 | 13.15 / 12.67 | Keep directions that predict Focus |
| Top inputs by correlation 20 / 40 | 20 / 40 | 16.29 / 15.74 | 17.39 / 18.29 | Simple supervised selection |
| Formula's own 8 inputs (upper bound) | 8 | 0.27 | 0.32 | Shows the label is a function of these |
| Constant guess | – | – | 24.22 | Floor for comparison |

Ablations (validation MAE; the full spectrum is 9.19):

| Information removed | MAE | Change |
|---|---|---|
| Calibration (resting spectrum subtraction) | 21.73 | **+12.54** |
| Raw spectrum (only the difference from rest kept) | 12.11 | +2.92 |
| Fp2 channel (Fp1 only) | 11.53 | +2.34 |
| 21 to 30 Hz | 11.27 | +2.08 |
| Delta (1 to 3 Hz) | 10.52 | +1.33 |
| Fp1 channel (Fp2 only) | 9.06 | -0.13 |

**What this means.**
- Calibration is by far the most important information: without it the model cannot tell a naturally high-power person from a focused one.
- Features cut the validation error from about 14 (raw EEG) to about 9 to 10.
- PCA with 12 components throws away what matters. PCA needs about 40 components to match the full spectrum, while PLS keeps the useful directions with 8.
- Selecting the inputs most correlated with Focus failed, because neighbouring frequency bins are near-copies of each other.
- High frequencies (21 to 30 Hz) and delta carry information. Fp2 alone is as good as both channels.
- The validation-selected model did not beat Experiment 4 on test. Two test participants (S051 at 28.6 and S058 at 18.8) have errors far above every validation participant, which explains much of the validation-to-test gap. One variant (band powers + entropies, test 9.89) looked very good on test but was not chosen by validation, so Part C re-checked it.

### 4.3 Part C: cross-validation over 55 participants

Cross-validated MAE (each person predicted by a model that never saw them). The interval is a 95 % participant-level bootstrap of the difference to the full spectrum.

| Variant | CV MAE | Per-person average | Worst person | Difference to spectrum |
|---|---|---|---|---|
| **Band powers + entropies + extras, robust z-score (`bands_ext_rz`)** | **9.23** | **8.85** | **20.4** | -1.04 (-3.18 to +0.93) |
| Spectrum + PCA 40 | 9.55 | 10.12 | 23.7 | -0.72 (-1.51 to -0.09), reliable |
| Spectrum + band powers + entropies | 9.94 | 10.08 | 25.5 | -0.33 |
| Spectrum (reference) | 10.27 | 10.54 | 26.7 | – |
| Band powers only | 10.27 | 10.27 | 26.1 | 0.00 |
| Band powers + entropies (the Part B lead) | 10.90 | 10.87 | 27.4 | +0.63 (-0.74 to +1.87) |
| Band powers + entropies + extras, no robust z | 10.97 | 10.92 | 23.8 | +0.70 |
| PLS 16 | 11.66 | 11.60 | 25.5 | +1.39, reliably worse |
| Spectrum with per-bin z-score | 13.40 | 12.17 | 34.3 | +3.13, reliably worse |
| Constant guess | 26.43 | 24.59 | 46.4 | – |

Effect of a shorter calibration (cross-validated MAE):

| Variant | Whole resting recording | First 15 windows (about 32 s) | First 8 windows (about 18 s) |
|---|---|---|---|
| Band powers + entropies | 10.90 | 11.10 | 13.84 |
| Band powers + entropies + extras | 10.97 | 11.66 | – |
| Band powers + entropies + extras, robust z | 9.23 | 10.91 | – |

Winner on the 9 held-out test participants (average of 3 seeds; the test set has now been seen twice, so treat as descriptive): **MAE 8.16, correlation 0.92, R² 0.84**. Single seeds: 7.76, 8.39, 9.51. No test participant is above 11.4.

Where the remaining error comes from (cross-validated, best variant; the last two columns use the true labels and are diagnostics, not achievable results):

| Check | MAE |
|---|---|
| Actual | 9.23 |
| After one global rescale of the predictions | 9.36 |
| If each person's average error were removed | 6.88 |
| After a per-person rescale | 5.86 |

**What this means.**
- The Part B lead was not confirmed: band powers + entropies is not better than the full spectrum in cross-validation. Its good test number was probably the luck of which 9 people were tested.
- Scaling each value by the person's own resting median and spread was the most useful change. Without it the same features score 10.97. This matches the main cause of the error (the formula is relative to each person's baseline). The interval against the spectrum still includes 0, so it is a strong hint, not proof.
- A short calibration costs error: about 1.7 points with 15 windows and about 3 with 8. The band needs a resting recording of at least about 30 s.
- The overall 0 to 100 scale is correct (average bias -0.2). About 2.4 of the 9.2 points come from some people's baselines being placed too high or low. The rest is scatter from short 4-second windows.

## 5. Overall interpretation

1. **The Focus score is computed by a formula.** Each window gives eight features, each compared with the person's resting median and spread, then weighted, summed and squashed to 0 to 100. A resting window lands near 50.
2. **Our model learns to copy that formula** from features that are its ingredients but not its exact recipe. It has to learn the ratios, the per-person baseline, the clipping and the sigmoid from 45 to 55 people. That is why the error is about 9 and not 0.
3. **What lowers the error:** calibration against the person's own rest (largest effect), scaling by that person's resting spread, using band-power-like features, and averaging seeds.
4. **What does not:** compressing the spectrum too far (PCA 12), picking inputs by correlation, shortening the calibration.
5. **In the product no model is needed for the score itself.** The band can compute the formula directly. The model matters for studying robustness to sampling rate and input choice.

## 6. Recommendations and decision needed

1. **Decision:** may the formula's own features be used as model inputs? If yes the error is near 0.3 but the model only copies the formula. If no, the realistic target is about 8 to 9 MAE.
2. Use the person's resting median and spread as the calibration in future models (largest honest gain).
3. Plan for a resting recording of at least 30 s on the real band, longer if possible.
4. Redefine wavelet entropy with fixed frequency bands (in Hz) instead of decomposition levels. This would remove most of the formula's sensitivity to the sampling rate.
5. More participants would reduce the per-person baseline error and give narrower intervals.

## 7. Limitations

- Focus is formula-derived, and calibration uses the same kind of resting recording that defines it. Low error does not prove the model measures real attention.
- Parts A and B use 10 validation and 9 test participants, so differences of about a point are not reliable. Part C has 55, but most intervals still include 0.
- The test set was read in Part A, Part B and once more for the Part C winner.
- PCA, PLS and correlation selection were each tried at a few sizes, not tuned. Part C used learning rates from Part B.
- Part A diagnostics resampled single 4 s windows. Experiments 3 and 4 resampled whole recordings.
- PhysioNet motor-task data at 160 Hz stands in for the CalmSync band (about 240 Hz). A real short calibration was not tested.
- Model checkpoints, per-window predictions and `validation_all_runs.csv` for Part B stayed in the Colab/Drive output folder and are not in the repository.

## 8. Files and reproducibility

| Content | Location |
|---|---|
| Part A report (rate robustness, resampler comparison) | [`results/report.md`](results/report.md) |
| Part B report (18 variants, ablations, per-participant errors) | [`results/part_b_160hz/report.md`](results/part_b_160hz/report.md) |
| Part C report (cross-validation, robust z-score, short calibration, offset check) | [`results/part_c_cv/report.md`](results/part_c_cv/report.md) |
| Result tables | [`results/validation_all_runs.csv`](results/validation_all_runs.csv), [`results/part_b_160hz/test_160hz_metrics.csv`](results/part_b_160hz/test_160hz_metrics.csv), [`results/part_c_cv/cv_summary.csv`](results/part_c_cv/cv_summary.csv), [`results/part_c_cv/cv_winner_test.json`](results/part_c_cv/cv_winner_test.json) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_spec/`](src/focus_spec): `diagnostics.py` (Part A checks), `spectral.py` (spectrum model), `ladder.py` (Part B), `cv.py` (Part C) |
| Tests (13) | [`tests/`](tests) |
| Colab runners | [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb), [`notebooks/run_part_c_on_colab.ipynb`](notebooks/run_part_c_on_colab.ipynb) |

Run: `PYTHONPATH=src python -m focus_spec.run all|partc --raw <raw> --work <work> --results results` (needs PhysioNet access).
