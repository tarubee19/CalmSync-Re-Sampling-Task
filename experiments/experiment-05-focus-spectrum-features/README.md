# Experiment 5: features instead of raw EEG, what information matters, and how low can the 160 Hz error go?

This page is written to be read on its own. Section 1 says what the problem was and what the supervisor asked. Sections 2 to 4 explain what was done and why, with the results and their interpretation. Section 5 lists what to do next. Full tables are in the report files linked in Section 8.

## 1. Background and goal

**The task.** CalmSync estimates a *Focus score* (0 to 100) from two forehead EEG channels (Fp1, Fp2). In our data the Focus score is *computed by a formula* from eight EEG features, relative to each person's own resting recording. We train a model to predict that score from the EEG. Its quality is measured by **MAE** (mean absolute error, in Focus points; lower is better). Guessing the middle value every time gives MAE 24.2.

**Where Experiment 4 left us.** Models that read the raw EEG samples, helped by a **calibration** (each prediction also sees that person's own resting recording), reached test MAE 11.3 to 13.4 at 160 Hz. Two problems remained: the error is still high, and the same model got worse when fed EEG at other sampling rates (100 Hz: 14 to 16, 80 Hz: 16 to 17, 320 Hz: 17 to 19).

**What the supervisor said.** Give the model *features* instead of raw EEG values. Try something like PCA (the eigenvalues and eigenvectors with the most variation). Try different ways of resampling that lose little information. And find out "what is affecting most".

**How we understood it (agreed with you).**
- Training stays at **160 Hz only**. The other sampling rates are not for training. They are only a tool to see which information is lost.
- The aim is a **lower MAE at 160 Hz**.
- PCA was only an example. We should try several feature and selection methods and explain why each was chosen.

## 2. Plain-language glossary

| Term | Meaning here |
|---|---|
| Calibration | The model is also given the person's own resting recording (about one minute, eyes open). The resting spectrum or feature values are subtracted from every task window, so the model sees "how different is this window from this person's rest". The Focus labels are computed against the same resting recording, so calibration gives the model the reference the labels use. |
| Spectrum | How much EEG power there is at each frequency (1 Hz wide bins, 1 to 30 Hz), on a log scale, per channel. Measured in Hz, so it means the same thing at any sampling rate. |
| Band power | Total power in a named frequency band: delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 (also low and high beta), gamma 30-45 Hz. The Focus formula is built from these. |
| Entropy | How spread out or irregular the signal's energy is. The formula uses two: spectral entropy and wavelet entropy. |
| PCA | Finds the directions in which the inputs vary most and keeps the top few. It does not look at Focus, so it can keep variation that is irrelevant and drop variation that matters. |
| PLS (partial least squares) | Like PCA, but chooses the directions that best predict Focus. |
| Ablation | Remove one piece of information and see how much the error rises. A big rise means that piece mattered. |
| Upper bound | A deliberately "too easy" test. Giving the model the formula's own eight inputs lets it relearn the formula, so a near-zero error only shows the label is an exact function of those inputs. |

## 3. Part A: does a rate-independent input fix the sampling-rate problem?

**Why.** A raw-EEG network counts in samples, and 4 seconds contains a different number of samples at each rate. A spectrum in Hz does not have that problem.

**What we did.**
1. Turned each 4 s window into a log spectrum (1 to 30 Hz, both channels), plus the same spectrum minus the person's resting spectrum (120 numbers). Two compressed versions with PCA (6 and 12 components) were tried as comparisons.
2. Everything else is unchanged from Experiments 3 and 4: data, windows, labels, the 45 / 10 / 9 participant split, training recipe. Selection used the 10 validation participants only.
3. Without any model, we recomputed the eight Focus features after resampling the same windows to 100, 80 and 320 Hz and compared four resampling methods.

**Results.**

| Model (trained at 160 Hz only) | Val MAE | Test 160 | Test 100 | Test 80 | Test 320 |
|---|---|---|---|---|---|
| Spectrum input (selected) | 9.19 | 13.92 | 13.92 | 13.92 | 13.92 |
| Spectrum + PCA 12 | 12.56 | 16.25 | 16.25 | 16.25 | 16.25 |
| Spectrum + PCA 6 | 13.26 | 16.18 | 16.18 | 16.18 | 16.18 |
| ShallowFBCSPNet (Exp. 4, raw EEG) | 14.11 | 11.28 | 14.53 | 16.27 | 18.01 |
| EEGNet (Exp. 4, raw EEG) | 14.77 | 13.19 | 14.45 | 16.03 | 19.11 |

How much each Focus feature changes when the same window is resampled (median relative change):

| Feature | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|
| EI, TBR, MWI, alpha, beta, theta | 0.04 % or less | 0.04 % or less | 0.04 % or less |
| Spectral entropy | 0.28 % | 1.41 % | 0.01 % |
| **Wavelet entropy** | **15.7 %** | **22.7 %** | **28.1 %** |
| Focus change caused by this alone (MAE) | 4.0 | 5.9 | 5.1 |

**Interpretation.**
- The spectrum model gives the same error at all four rates (the numbers differ only in the third decimal). The rate problem is solved *for the model*.
- Six of the eight Focus features hardly change with the rate. **Wavelet entropy changes a lot**, because its four wavelet levels cover different frequencies at each rate. Pushing resampled features through the formula changes Focus by 4 to 6 points with no model involved. So part of Experiment 4's drop at other rates comes from the *formula*, not only from the models. This is a likely explanation but it was not tested directly.
- The choice of resampling method hardly matters: the four methods differ by less than 0.2 Focus points. So the mentor's "downsample so that little information is lost" is already satisfied by any reasonable filter. The loss is in the feature definition, not the filter.
- The spectrum model was better on validation (9.19 against 13.8 to 14.9) but **not better on test at 160 Hz** (13.92 against 11.3 to 13.4). With 10 and 9 participants this gap can be chance (see Part B, Section 4).

## 4. Part B: lowering the 160 Hz error, and finding what matters

**Why.** This is the main goal. We compared 18 input variants. Each was chosen for a reason (column "why" in the report). All are trained at 160 Hz with calibration on the same split. Selection used validation MAE averaged over 3 seeds, only among the groups *feature* and *reduce*.

| Variant | Inputs | Val MAE | Test MAE | Why we tried it |
|---|---|---|---|---|
| Full spectrum (selected) | 120 | 9.19 | 13.92 | Reference |
| Band powers | 16 | 9.94 | 13.31 | Focus is built from band powers |
| **Band powers + entropies** | 20 | 9.91 | **9.89** | The formula also uses two entropies |
| Spectrum + band powers + entropies | 140 | 9.64 | 13.15 | Everything |
| PCA 12 / 24 / 40 | 12 / 24 / 40 | 12.56 / 10.06 / 9.47 | 16.25 / 14.01 / 13.83 | Mentor's example: keep directions of largest variation |
| PLS 8 / 16 | 8 / 16 | 9.87 / 9.62 | 13.15 / 12.67 | Keep directions that predict Focus |
| Top inputs by correlation 20 / 40 | 20 / 40 | 16.29 / 15.74 | 17.39 / 18.29 | Simple supervised selection |
| Formula's own 8 features (upper bound) | 8 | 0.27 | 0.32 | Shows the label is an exact function of them. Not a result |
| Constant guess | – | – | 24.22 | Floor for comparison |

**Which information does the error depend on (ablations, validation MAE; full spectrum is 9.19)?**

| Removed | MAE | Change |
|---|---|---|
| Calibration (resting spectrum subtraction) | 21.73 | **+12.54** |
| Only the difference from rest kept (raw spectrum removed) | 12.11 | +2.92 |
| Fp2 removed (Fp1 only) | 11.53 | +2.34 |
| 21 to 30 Hz removed | 11.27 | +2.08 |
| Delta (1 to 3 Hz) removed | 10.52 | +1.33 |
| Fp1 removed (Fp2 only) | 9.06 | –0.13 |

**Interpretation, in simple terms.**
1. **Calibration is by far the most important piece of information.** Without it the model cannot tell a naturally high-power person from a focused one. This is why a short, good calibration on the band matters so much.
2. **Features lowered the validation error by 4 to 5 points** compared with raw EEG (about 9 against 14). A small network learns from band-like features more easily than from raw samples.
3. **PCA at 12 components throws away what matters** (12.56). At 40 components it is as good as the full spectrum. PLS keeps the useful directions with far fewer numbers (9.87 with 8). This is the practical answer to "when to use PCA or something else": PCA when you just need to shrink without caring about the target, PLS when the target is known.
4. **Picking the inputs most correlated with Focus failed** (about 16). Neighbouring frequency bins are almost copies of each other, so it keeps many near-duplicates and loses variety.
5. **High frequencies and delta carry information:** removing 21 to 30 Hz costs 2.1 points, delta 1.3. Fp2 alone is as good as both channels, so Fp1 adds little on validation.
6. **The formula's own eight features give an error near zero.** That is the formula being relearned, not focus being predicted from EEG. Please check with the supervisor whether such inputs are allowed. We keep them only as an upper bound.
7. **Why test and validation disagree.** The validation rule picked the full spectrum (test 13.92, no better than Experiment 4). Two test participants, S051 (error 28.6) and S058 (18.8), are far worse than every validation participant and explain much of the gap. Band powers + entropies scored 9.89 on test (correlation 0.915) but only 9.91 on validation, and was seen *after* the test run. It is a lead, not a result. Part C below is designed to settle it.

## 5. Part C: confirming the lead with cross-validation (done)

**Why.** One validation set of 10 people and one test set of 9 people are too small to decide between variants that differ by a few points. Part C splits the 55 train and validation participants into 5 groups *by participant*. Each person is predicted by a model that never saw them, so every variant has an error for all 55 people. A participant-level bootstrap gives an interval for the difference to the full spectrum. The test participants are not used for any decision.

**New variants.** (a) *bands_ext*: band powers and entropies plus 14 features that are not Focus-formula inputs (relative powers, Hjorth complexity, coherence, FAA, kurtosis, corrected theta and beta). (b) **`_rz` calibration**: each value is scaled by the person's own resting median and spread (the formula's own style of baseline) instead of only subtracting the resting average. (c) **Short calibrations** that use only the first 15 or 8 resting windows (about 32 s or 18 s).

**Results (cross-validated MAE over 55 participants; full table in `results/part_c_cv/report.md`).**

| Variant | CV MAE | Difference to spectrum (95 % interval) |
|---|---|---|
| bands_ext_rz (best) | 9.23 | -1.04 (-3.18 to 0.93) |
| Spectrum + PCA 40 | 9.55 | -0.72 (-1.51 to -0.09), reliable |
| Spectrum + band powers + entropies | 9.94 | -0.33 (-1.21 to 0.44) |
| Spectrum (reference) | 10.27 | – |
| Band powers only | 10.27 | 0.00 |
| Band powers + entropies (the Part B lead) | 10.90 | +0.63 (-0.74 to 1.87) |
| bands_ext | 10.97 | +0.70 |
| PLS 16 | 11.66 | +1.39, reliably worse |
| bands_ext_rz, first 15 resting windows only | 10.91 | +0.64 |
| bands_entropy, first 8 resting windows only | 13.84 | +3.57, reliably worse |
| Spectrum with per-bin z-score | 13.40 | +3.13, reliably worse |
| Constant guess | 26.43 | – |

**Interpretation.**
- **The Part B lead was not confirmed.** Band powers + entropies is not better than the spectrum in cross-validation. Its good test number was probably the luck of which 9 people were tested.
- **Scaling by the person's own resting spread helps most.** `bands_ext_rz` has the lowest error, the lowest per-person average (8.85) and the best worst-case person (20.4 against 26.7). It is 1.7 points better than the same features without the scaling. This matches the main reason for the high error, that the formula is relative to each person's resting median and spread. The interval against the spectrum still includes 0, so this is a strong hint, not proof.
- **PCA with 40 components** is the one variant reliably better than the full spectrum. PLS was reliably worse here, so its Part B validation result should not be trusted.
- **A short calibration costs error:** about 1.7 points with 15 windows and about 3 with 8. The band needs a resting recording of at least about 30 s.
- **Test participants:** the seed-averaged winner has test MAE 8.16 (correlation 0.92), against 11.3 to 13.4 for Experiment 4 and 13.9 for the Part B spectrum model. It was chosen by cross-validation, but the test set has now been seen twice, so 9.2 is the more honest estimate.

**How to re-run:** `notebooks/run_part_c_on_colab.ipynb` (about 30 minutes).

## 6. What to do next

1. **Use the person's resting median and spread as the calibration** (the `_rz` idea) in the next models, and test it with more participants. It is the most promising lever found so far.
2. **Ask the supervisor** whether the formula's own features may be used as inputs. If yes, the error is near zero but the model has only relearned the formula. If no, the realistic target is about 9 to 10 MAE.
3. **Short calibration.** Part C shows a 15-window calibration costs about 1.7 points and 8 windows about 3. Ask how long the real calibration will be.
4. **Fix wavelet entropy for other rates** by defining its bands in Hz instead of decomposition levels. This would remove most of the rate-related error that comes from the formula.
5. **More participants and features.** More resting-state variety and features beyond the formula's eight would make low error mean more than relearning the formula.

## 7. Limitations

- Focus is formula-derived. Calibration uses the same kind of resting recording that defines it. Low error does not prove the model measures real attention.
- Only 10 validation and 9 test participants in Parts A and B. Differences of a point or less are not reliable.
- PCA, PLS and correlation selection were each tried at a few sizes, not tuned.
- Window-level resampling was used for the Part A diagnostics. Experiments 3 and 4 resampled whole recordings.
- PhysioNet motor-task data at 160 Hz is a stand-in for the CalmSync band (about 240 Hz). A real short calibration was not tested.
- The repository holds reports, selections and diagnostics. Per-model test predictions (Part A `final/`) and checkpoints (`runs/`) stayed in the Drive folder `exp5_results`.

## 8. Files and reproducibility

| Content | Location |
|---|---|
| Part A report (rate robustness, resampler comparison) | [`results/report.md`](results/report.md) |
| Part B report (all 18 variants, ablations, per-participant errors) | [`results/part_b_160hz/report.md`](results/part_b_160hz/report.md) |
| Part C report (cross-validation, `_rz` calibration, short calibration) | [`results/part_c_cv/report.md`](results/part_c_cv/report.md), [`cv_summary.csv`](results/part_c_cv/cv_summary.csv), [`cv_winner_test.json`](results/part_c_cv/cv_winner_test.json) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_spec/`](src/focus_spec): `diagnostics.py` (Part A checks), `spectral.py` (spectrum model), `ladder.py` (Part B), `cv.py` (Part C) |
| Tests (13) | [`tests/`](tests) |
| Colab, Parts A and B | [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) |
| Colab, Part C | [`notebooks/run_part_c_on_colab.ipynb`](notebooks/run_part_c_on_colab.ipynb) |

Run: `PYTHONPATH=src python -m focus_spec.run all|partc --raw <raw> --work <work> --results results` (needs PhysioNet access). Experiment 3 and 4 result files are hash-checked before and after every run. Test windows can only be read by the final steps.
