# Experiment X: trying different approaches to lower the Focus error at 160 Hz

## In simple terms (read this first)

**The problem.** Focus is a score from 0 to 100 that the CalmSync formula computes from two EEG channels. The formula uses eight numbers taken from each 4-second window (band powers, ratios, two entropies) and compares them with the person's own resting recording. We want a model that predicts this score from EEG at 160 Hz with a small error (MAE), so that we can then see what changes at other sampling rates. Earlier models stayed at an error of about 7 to 14 points.

**What we found out before this experiment.** The formula is an exact function of the window. When a model is given the eight true feature values, its error is about 0. So the remaining error does not come from noisy labels or from a scaling problem. It comes from models having to learn the eight features from the signal.

**What we tried here, and why.**
1. *Compute the features exactly from the raw signal (approach B).* If the formula is an exact function of the window, we can simply write the same steps as code and keep them differentiable. This gives an error of about 0 at 160 Hz, so 160 Hz becomes a true ground truth to compare other rates with.
2. *Let a model learn the filters (approach A).* A learnable filter bank starts with wrong frequency bands and has to find the theta, alpha and beta bands by itself. We wanted to know whether a model can discover the formula from data.
3. *Give the model the person's baseline as input (approach D).* The score depends on the person's resting recording, so we fed the resting spectrum to the network instead of running the network separately on resting windows.
4. *Find where the error comes from (approach C).* We replaced one predicted feature at a time, and the baseline, by the true value to see which one carries the error.

**What it showed.**
- The exact route works (error about 0) and stays within 0.5 points down to 80 Hz when the signal is resampled with FFT and brought back to 160 Hz.
- The learnable filter bank found the right bands (theta 3.9-8.2, alpha 8.0-13.0, beta 13.0-29.3 Hz against the formula's 4-8, 8-13 and 13-30), but its error stayed at about 7.7 on the test participants. Finding the bands is not the limit.
- Giving the baseline as input made things worse (test error 13.7).
- No single feature explains the error. It is spread over all eight features and the baseline. Raw feature values are predicted well, but the formula divides by the person's small baseline spread, which magnifies small errors, and about 25 score points correspond to one unit of the weighted z-score sum.
- The learned models behave the same at every sampling rate, so resampling adds almost nothing to their error.

**What it means.** At 160 Hz we can reproduce the score exactly by following the formula. A model that has to learn the features can only approximate them, and the approximation error is what we measure. A learned model would be useful only if the real labels are not exactly the formula.

Goal: at 160 Hz, predict the Focus score (0 to 100) from EEG with as little error as possible, then see how the same frozen models behave when the signal comes from another sampling rate. Data, windows, labels, split and preprocessing are exactly those of Experiments 3 to 6. Models are trained and selected on the validation participants only. The test participants (9, 4851 windows) are evaluated once.

## Approaches

| Label | Approach | What it tests |
|---|---|---|
| B | **Exact feature layer.** The eight Focus features computed from the raw 160 Hz window in torch (Welch spectrum, band powers, spectral and wavelet entropy), then the fixed Focus formula. | The raw EEG to features to formula route. It is the 160 Hz reference and it can be trained through. |
| A | **Learnable filter bank.** Three band-pass filters (theta, alpha, beta) with learned lower and upper edges, started at wrong edges (3-9, 7-14, 12-28 Hz). Band power is the variance that passes the filter; entropies and the formula stay fixed. | Can a model find the formula's bands from the EEG alone? |
| D | **Calibration-aware network.** Input is the window's log-spectrum minus the person's resting log-spectrum, plus the resting spectrum. It predicts the eight z-scores; the formula weights are fixed. | Does giving the baseline to the network lower the error? |
| C | **Error-source diagnostic** on the Experiment 6 two-stage models. One predicted feature, or the baseline, is replaced by its true value and the error is re-measured. | Which feature or step causes the two-stage error? |

## Results

**Table 1. The torch feature layer against the earlier numpy features (5733 validation windows)**

| Check | Result |
|---|---|
| Largest relative difference over the eight features | about 1e-15 |
| Focus MAE of the torch layer plus formula against the labels | 0.0000015 |

What this means, in simple terms:
- Computing the eight features from the raw 160 Hz window in torch gives the same numbers as the earlier code, so the formula at 160 Hz is an exact ground truth.
- The layer is differentiable, so parts of it (for example the filters) can be learned while the rest stays fixed.

**Table 2. Validation MAE at 160 Hz (3 seeds each)**

| Model | Learning rate | Mean MAE | SD | Pearson |
|---|---|---|---|---|
| A learnable filter bank | - | 7.80 | 0.03 | 0.92 |
| D calibration-aware network | 0.001 | 10.74 | 0.31 | 0.88 |
| D calibration-aware network | 0.003 | 11.07 | 0.14 | 0.88 |

**Table 3. Band edges found by the learnable filter bank (started at 3-9, 7-14 and 12-28 Hz)**

| Seed | Theta (Hz) | Alpha (Hz) | Beta (Hz) |
|---|---|---|---|
| 20261215 | 3.9-8.2 | 8.0-13.0 | 13.2-29.8 |
| 20261216 | 3.9-8.2 | 8.0-13.0 | 13.0-29.3 |
| 20261217 | 3.9-8.2 | 8.0-13.0 | 13.0-29.3 |
| Formula | 4-8 | 8-13 | 13-30 |

What these two tables mean, in simple terms:
- The filter bank found the formula's bands on its own, from wrong starting points, in all three seeds.
- Even so, its error stays at about 7.8. Finding the bands is not what limits the error.
- Giving the network the person's resting spectrum made it worse, not better (Table 4 shows a bias of about 11 points too low on the test participants).

**Table 4. Test MAE at 160 Hz (9 participants, evaluated once)**

| Model | MAE | RMSE | Pearson | Mean shift |
|---|---|---|---|---|
| Exact formula (torch layer) | 0.00 | 0.00 | 1.00 | 0.00 |
| A learnable filter bank, mean of 3 seeds | 7.70 | 11.23 | 0.92 | +1.36 |
| A learnable filter bank, seed 1 | 7.99 | 11.85 | 0.91 | +1.90 |
| D calibration-aware, mean of 3 seeds | 13.74 | 19.59 | 0.81 | -10.94 |
| D calibration-aware, seed 1 | 13.22 | 19.41 | 0.81 | -10.15 |

For reference, the Experiment 6 two-stage models had a test MAE of 7.4 to 7.8 and the Experiment 5 spectrum model 13.9.

**Table 5. Test MAE at other sampling rates (FFT resampling, then back to 160 Hz), frozen models, 60 windows per participant**

| Model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|---|---|---|---|---|
| Exact formula | 0.47 | 0.06 | 0.00 | 0.00 |
| A learnable filter bank, mean of 3 seeds | 7.22 | 7.12 | 7.12 | 7.12 |
| D calibration-aware, mean of 3 seeds | 12.88 | 12.90 | 12.90 | 12.90 |

What this means, in simple terms:
- With FFT resampling and a return to 160 Hz, the exact formula stays within 0.5 points down to 80 Hz.
- The learned models barely change with the sampling rate. Their error is the 160 Hz error, not something added by resampling.

**Table 6a. Experiment 6 two-stage models, validation MAE with parts replaced by the truth**

| Model | As deployed | True baseline | True task features | Everything true |
|---|---|---|---|---|
| two_stage_raw_spec30 | 5.86 | 4.71 | 6.26 | 0.00 |
| two_stage_raw_spec39 | 5.96 | 4.98 | 6.28 | 0.00 |

**Table 6b. Validation MAE if only this one part were perfect (everything else still predicted)**

| Part made perfect | two_stage_raw_spec30 | two_stage_raw_spec39 |
|---|---|---|
| EI | 4.63 | 5.50 |
| TBR | 5.66 | 5.44 |
| MWI | 5.58 | 5.74 |
| alpha | 5.32 | 5.69 |
| beta | 6.58 | 6.42 |
| theta | 5.86 | 5.96 |
| spectral entropy | 5.47 | 5.52 |
| wavelet entropy | 5.20 | 4.83 |
| per-person average error removed | 4.75 | 5.18 |

**Table 7. How well each formula feature is predicted by the two-stage models (validation)**

| Feature | z-score correlation (spec30 / spec39) | Typical z-score error (spec30 / spec39) | Raw-value correlation (spec30 / spec39) | Weight x spread of z |
|---|---|---|---|---|
| EI | 0.958 / 0.970 | 0.51 / 0.44 | 0.986 / 0.987 | 0.93 |
| TBR | 0.982 / 0.978 | 0.29 / 0.34 | 0.993 / 0.993 | 0.91 |
| MWI | 0.980 / 0.983 | 0.29 / 0.28 | 0.991 / 0.988 | 0.44 |
| alpha | 0.966 / 0.968 | 0.44 / 0.44 | 0.988 / 0.988 | 0.45 |
| beta | 0.979 / 0.978 | 0.40 / 0.41 | 0.986 / 0.990 | 1.47 |
| theta | 0.956 / 0.955 | 0.42 / 0.44 | 0.996 / 0.996 | 0.03 |
| spectral entropy | 0.964 / 0.957 | 0.42 / 0.46 | 0.990 / 0.992 | 0.44 |
| wavelet entropy | 0.851 / 0.863 | 0.89 / 0.90 | 0.963 / 0.965 | 0.36 |

What Tables 6 and 7 mean, in simple terms:
- No single feature or step explains the error. Making any one feature perfect lowers the error by at most about 1 point (from about 5.9 to 4.6 to 5.5), and making beta perfect on its own even raises it, because the errors of different features partly cancel each other.
- The two best single fixes are the baseline (about 5.9 to 4.7 or 5.0) and the wavelet entropy (the least well predicted feature, correlation 0.85 to 0.86).
- Every feature is predicted well in raw terms (correlation 0.96 to 0.996). The correlation drops once the value is turned into a z-score, because dividing by the person's small baseline spread magnifies small errors.
- Rough size of the effect: near the middle of the Focus scale one unit of the weighted z-score sum moves the score by about 25 points. Several features each wrong by 0.3 to 0.5 z-units therefore add up to a few points of error. To reach an error near 1, each feature would need to be accurate to roughly 0.1 z-units or better.

## Round 2: lowest error, trained on exact labels with augmentation

Round 2 keeps the formula untouched. Training windows are augmented (amplitude scale, channel swap, sign flip, time reversal, mixing two windows) and the label of every augmented window is recomputed exactly with the feature layer, so no label is guessed. Models are trained at 160 Hz only. Test participants (9) were evaluated once.

**Table 8. Validation MAE at 160 Hz (deployed = model alone; hybrid = model with the exact entropies plugged in)**

| model | what it is | val MAE | val MAE hybrid |
|:--|:--|--:|--:|
| welch_bands | the formula's own Welch band powers, only the 3 band edges learned | 0.0009 | 0.0009 |
| mlp_loglin | MLP on log and linear spectrum | 5.33 | 3.86 |
| mlp_loglin_weighted | same, loss weighted by each feature's weight in the formula | 4.31 | 3.23 |
| mlp_loglin_big_long | larger MLP (512, 256, 128), 10000 steps | 3.91 | 3.03 |
| mlp_log | MLP on log spectrum | 5.51 | 4.24 |
| shallow | ShallowNet-style network on the spectrum | 6.51 | 6.39 |

**Table 9. Test MAE at 160 Hz (9 participants, once, 4851 windows)**

| model | MAE | MAE hybrid | RMSE |
|:--|--:|--:|--:|
| welch_bands | 0.0007 | 0.0007 | 0.0010 |
| mlp_loglin_big_long | 3.50 | 3.17 | 5.30 |
| mlp_loglin_weighted | 4.60 | 4.03 | 6.18 |
| mlp_loglin | 8.37 | 7.28 | 11.75 |

**Table 10. Test MAE when the signal is recorded at another rate (FFT resampling, returned to 160 Hz, models frozen)**

| model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|:--|--:|--:|--:|--:|
| welch_bands | 0.47 | 0.06 | 0.0007 | 0.0007 |
| mlp_loglin_big_long | 6.34 | 3.72 | 3.72 | 3.72 |
| mlp_loglin_weighted | 7.51 | 4.77 | 4.77 | 4.77 |
| mlp_loglin | 8.88 | 8.66 | 8.65 | 8.65 |

In simple terms:
- The earlier filter bank's 7.8 came from measuring band power by variance. Measuring it the way the formula does (Welch, trapezoid) and learning only the three band edges gives an error of about 0.001. It starts from wrong edges (3 to 9, 7 to 14, 12 to 28 Hz) and lands on the formula's own bands (4 to 8, 8 to 13, 13 to 30 Hz), so it finds the formula rather than changing it.
- A plain network that has to learn the whole computation stays at 3.5 to 8 on test. More weight on the important features, a larger network and longer training lowered it from 8.4 to 3.5, and the curve was still falling.
- The cross-rate table uses 60 windows per participant, so its 160 Hz column differs slightly from Table 9.
- The 80 Hz column loses information above 40 Hz, which is why even the exact model reads 0.47 there. Learned models lose more at 80 Hz (3.5 to 6.3 for the best).

## Round 3: the best learned models over 3 seeds

Round 2 reported one run per model. Round 3 repeats the two best learned (non-structured) models with 3 seeds each, same training and the same validation-only selection, and evaluates the 9 test participants once more, now for all six runs. The earlier 3.50 in Table 9 is seed 0 of the first model.

**Table 11. Validation MAE at 160 Hz, 3 seeds**

| model | seed 0 | seed 1 | seed 2 | mean | sd |
|:--|--:|--:|--:|--:|--:|
| larger MLP, 10000 steps | 3.91 | 3.34 | 3.04 | 3.43 | 0.44 |
| larger MLP, weighted loss, 16000 steps | 3.33 | 3.35 | 3.07 | 3.25 | 0.15 |

**Table 12. Test MAE at 160 Hz, 3 seeds (9 participants, 4851 windows)**

| model | seed 0 | seed 1 | seed 2 | mean | sd | min | max | mean with exact entropies |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| larger MLP, 10000 steps | 3.50 | 5.01 | 4.51 | 4.34 | 0.77 | 3.50 | 5.01 | 3.91 |
| larger MLP, weighted loss, 16000 steps | 3.76 | 5.91 | 3.65 | 4.44 | 1.27 | 3.65 | 5.91 | 3.97 |

**Table 13. Test MAE at other sampling rates (mean of 3 seeds, FFT resampling, back to 160 Hz)**

| model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|:--|--:|--:|--:|--:|
| larger MLP, 10000 steps | 7.51 | 4.39 | 4.38 | 4.38 |
| larger MLP, weighted loss, 16000 steps | 6.57 | 4.21 | 4.21 | 4.21 |

In simple terms:
- The honest test error of the learned models is about 4.3 to 4.4, not 3.5. The 3.5 was the best of the three seeds.
- The seeds differ by up to 2.3 points on test (3.65 to 5.91), more than on validation (sd 0.15 to 0.44). With only 9 test participants, the result depends on how well each run suits those people.
- Validation (about 3.3) is lower than test (about 4.4). The checkpoint of each run was chosen on validation, so validation is slightly optimistic.
- Against the Experiment 6 two-stage model (7.4 to 7.8 on test), the learned models are better by about 3 points. This comparison changes several things at once (augmentation, input, loss, size, training length). No run without augmentation has been made, so the gain cannot be assigned to augmentation alone.
- Both models behave the same at 100, 160 and 320 Hz. At 80 Hz the error rises to 6.6 to 7.5.
- The cross-rate columns use 60 windows per participant, so their 160 Hz value differs slightly from Table 12.

## Conclusions

1. The raw EEG to features to formula route at 160 Hz is valid and exact (Table 1). It is the right ground truth, and it also holds at other rates when the signal is resampled with FFT and returned to 160 Hz (Table 5).
2. A learnable filter bank can rediscover the formula's own bands from data (Table 3). The variance-based version stays at 7.7 on test because of the way it measures band power; the Welch-based version in round 2 reaches about 0.001 (Tables 8 and 9) and is robust to sampling rate down to 100 Hz (Table 10).
3. Among models that do not use the formula's structure, the test error over 3 seeds is about 4.3 to 4.4 (Table 12; best single seed 3.5), against 7.4 to 7.8 for the Experiment 6 two-stage models. The seed-to-seed spread on test is large (up to 2.3 points), so single numbers should not be quoted.
4. Handing the network the person's resting spectrum did not help (Tables 2 and 4). It is a negative result.
5. The remaining error of the learned models is spread over all eight features and the baseline (Tables 6 and 7). It is approximation error from learning exact functions of the window, not a scaling problem and not a sampling-rate problem.
6. Because the labels are the formula, the exact layer gives about 0 error. A learned model can only be useful in a setting where the true label differs from the formula; there the learnable filter bank and the two-stage design are the starting points.

## Limitations

- The augmentation (Round 2 and 3) was not ablated: the gain over Experiment 6 comes from augmentation, input, loss, size and training length together.
- The test set was evaluated in Round 2 and again in Round 3 (new seeds of the same designs). The design was chosen on validation, but the test set is not untouched.
- The test participants have been used in earlier experiments (3 to 6). Selection in this experiment used validation only.
- Cross-rate numbers use FFT resampling and the return-to-160-Hz path chosen in Experiment 6, on 60 windows per participant, with three rates.
- The diagnostic (Tables 6 and 7) covers the Experiment 6 two-stage models only, and on validation participants.
- The report tables in this README were transcribed from the Colab run output; the generated files are in the Drive folder `exp7_results`.

## Run

`python -m focus_x.run all --raw data_raw --work data_work --results results` (or the Colab notebook in `notebooks/`).
Steps: `check`, `train`, `final` (test set, once), `crossrate`, `diagnose`, `report`. Experiment 3, 5 and 6 result files are hash-checked and never modified.
