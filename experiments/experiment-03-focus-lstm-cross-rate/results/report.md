# Experiment 3: sampling-rate robustness of an LSTM Focus model

## A. Research question

**Can an LSTM trained on raw 160 Hz EEG keep its Focus predictions when the same EEG windows are supplied at 100, 80 and 320 Hz?**

A single model is trained at 160 Hz only and then evaluated, unchanged, on the same held-out windows at four sampling rates. Only the sampling rate of the model input varies; the target is fixed. This isolates the effect of the input rate from any change in the target definition or in training.

A second, smaller LSTM was added to examine whether model capacity affects predictive performance and sensitivity to sampling-rate changes. It uses the same data, split, targets and evaluation; only its size differs from the reference model.

## B. Dataset and experimental setup

| Item | Setting |
|---|---|
| Dataset | PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) v1.0.0, native sampling rate 160 Hz |
| Model input | Raw Fp1 and Fp2 only (tensor: batch × time × 2) |
| Baseline recording | Run R01 (rest, eyes open) of each participant |
| Supervised recordings | Runs R03–R14. Only the EEG is used; motor-task labels are never used as targets |
| Windows | 4 s length, 2 s step, first and last 2 s of each recording excluded; the same start times at every rate |
| Participants | 109 requested; 64 included. Excluded: 43 with fewer than 10 clean baseline windows, 2 with fewer than 20 usable task windows |
| Usable data | 739 recordings; 26,437 of 44,748 candidate windows passed quality control |
| Split (by participant, seed 20261215) | Train 45 participants (15,853 windows); validation 10 (5,733); test 9 (4,851) |
| Test participants | S038, S040, S042, S047, S051, S058, S080, S084, S107 |

All windows of a participant, at every sampling rate, belong to the same split. Participant lists and window counts are in [`participants.csv`](participants.csv) and [`paired_manifest.csv.gz`](paired_manifest.csv.gz).

**Preprocessing and quality control.** The EDF files are already in µV, so no counts conversion is applied (the BrainLink counts-to-µV conversion in the formula reference does not apply to this dataset). Each recording is filtered once at 160 Hz, zero-phase, before any resampling: notch at 50 Hz and 60 Hz (Q = 30), Butterworth order-4 high-pass at 0.5 Hz and low-pass at 45 Hz. A third-order polynomial is removed from every window and channel. Windows are rejected if peak-to-peak amplitude exceeds 400 µV, if a channel is flat or contains an identical-value run of 0.1 s or more, or if a feature is non-finite. This decision is made on the 160 Hz window and applied to all rates. The 60 Hz notch was added to the 50 Hz notch of the reference because EEGMMIDB was recorded under 60 Hz mains.

**Sampling-rate conditions.** All four versions are derived from the same filtered 160 Hz signal and cut at identical start times, so each window exists at every rate.

| Rate | Samples per 4 s window | Derivation |
|---|---|---|
| 160 Hz | 640 | Filtered original signal |
| 100 Hz | 400 | Polyphase resampling with a Kaiser anti-aliasing FIR (flat to 40 Hz, at least 60 dB attenuation from 50 Hz) |
| 80 Hz | 320 | Same method (flat to 32 Hz, at least 60 dB from 40 Hz) |
| 320 Hz | 1280 | Polyphase 2× interpolation with an anti-imaging FIR (flat to 64 Hz, at least 60 dB from 80 Hz) |

Sequences are not resized: each rate is fed to the LSTM at its own length, so the number of samples per 4 s window differs between rates. Channel normalisation (one mean and SD per channel) is fitted on the 160 Hz training windows and applied unchanged to every rate.

## C. Focus target generation

The target is the CalmSync Focus score defined in the formula reference (5 December 2026), computed by a separate label pipeline. **The eight engineered features below are used only to calculate the target. The LSTMs never receive them; they receive raw Fp1/Fp2 EEG only.**

**Frequency bands** (inclusive edges), taken from the 160 Hz window:

| Band | Range (Hz) | Band | Range (Hz) |
|---|---|---|---|
| Delta (δ) | 0.5–4 | Low beta | 13–20 |
| Theta (θ) | 4–8 | High beta | 20–30 |
| Alpha (α) | 8–13 | Gamma (γ) | 30–45 |
| Beta (β) | 13–30 | Total (for relative power) | 0.5–45 |

Band power is the trapezoidal integral of a Welch spectrum (1 s segments, 50 % overlap). "Average" power means the mean over Fp1 and Fp2. Gamma is not a direct input to the formula.

**The eight Focus features.** Each is computed for every 4 s window.

| # | Feature | Definition | What it reflects | Sign flipped? | LDA weight | Net effect of a higher value on Focus |
|---|---|---|---|---|---|---|
| 1 | Engagement index (EI) | $\dfrac{\beta}{\alpha+\theta}$ (average powers) | Alertness, task engagement | No | +0.436 | Raises (+0.436) |
| 2 | Theta/beta ratio (TBR) | $\dfrac{\theta}{\beta}$ | Inattention, drowsiness | Yes | +0.367 | Lowers (−0.367) |
| 3 | Mind-wandering index (MWI) | $\dfrac{\text{relative }\theta}{\text{relative }\alpha}$ | Inward-directed attention | Yes | −0.206 | Raises (+0.206) |
| 4 | Alpha power | $\alpha$ (average) | Relaxed idling | Yes | −0.206 | Raises (+0.206) |
| 5 | Beta power | $\beta$ (average) | Activation; also muscle activity | No | −0.513 | Lowers (−0.513) |
| 6 | Theta power | $\theta$ (average) | Effort, drowsiness | Yes | +0.013 | Lowers (−0.013, negligible) |
| 7 | Spectral entropy | Shannon entropy of the normalised power spectrum up to 45 Hz, divided by $\log_2$(number of bins); mean of both channels | How spread out the spectrum is (0–1) | No | +0.173 | Raises (+0.173) |
| 8 | Wavelet entropy | Entropy of the energy across the levels of a 4-level Haar wavelet decomposition (Fp1) | Complexity across time scales (0–1) | No | +0.153 | Raises (+0.153) |

Relative power is band power divided by the total 0.5–45 Hz power of the channel. The "net effect" column is the LDA weight multiplied by the sign flip. The weights come from the formula reference and were not refitted here.

**Scoring.** Every feature $f$ is converted to a robust z-score against the participant's own resting baseline (the clean windows of recording R01), clipped to ±5:

$$z_f = \operatorname{clip}\left(\frac{f - \operatorname{median}_{\text{baseline}}}{1.4826 \cdot \operatorname{MAD}_{\text{baseline}}},\ -5,\ +5\right)$$

The signs of $z$ for TBR, MWI, alpha power and theta power are flipped so that a positive value always points towards focus. The weighted sum and the final score are

$$\text{LDA} = 0.436\,z_{EI} + 0.367\,z_{TBR} - 0.206\,z_{MWI} - 0.206\,z_{\alpha} - 0.513\,z_{\beta} + 0.013\,z_{\theta} + 0.173\,z_{SE} + 0.153\,z_{WE}$$

$$\text{Focus} = 100 \cdot \frac{1}{1 + e^{-\text{LDA}}}$$

The score lies between 0 and 100, and a window equal to the participant's baseline median scores 50. A feature with zero baseline MAD would receive $z=0$ (this did not occur), and windows with non-finite or zero band power are rejected.

**The label is computed once, from the native 160 Hz window, and the same value is the target for the 100, 80 and 320 Hz versions of that window.** Labels are not recomputed from resampled signals, so the target definition does not change with the input rate. Targets are in [`labels.csv.gz`](labels.csv.gz) and baseline statistics in [`baseline_statistics.csv`](baseline_statistics.csv).

Across the 26,437 usable windows the target has mean 49.8 and SD 29.7 (5th–95th percentile 5.7–95.7). The median within-participant SD is 20.2, so the target varies substantially within individuals.

## D. Model comparison

| Property | Reference LSTM | Compact LSTM |
|---|---|---|
| LSTM layers | 2 | 1 |
| Hidden units | 64 | 32 |
| Dropout | 0.2 | 0.2 |
| Trainable parameters | 54,849 | 6,721 |
| Input | Raw Fp1/Fp2 | Raw Fp1/Fp2 |
| Training rate | 160 Hz | 160 Hz |
| Evaluation rates | 160, 100, 80, 320 Hz | 160, 100, 80, 320 Hz |
| Best validation MAE (selected epoch) | 20.01 (epoch 1) | 21.39 (epoch 5) |
| Epochs run | 13 | 17 |

Both models share the architecture below and differ only in the LSTM size: LSTM → mean and standard deviation of the hidden states over time → dropout → linear layer (32 units) → ReLU → linear → sigmoid × 100. Pooling over time lets one network accept sequences of any length. Dropout 0.2 is applied in the head, and also between the two LSTM layers of the reference model (a single-layer LSTM has no between-layer dropout).

Both models were trained under identical conditions: Adam (learning rate 0.001, weight decay 0.0001), Huber loss (δ = 5), batch size 128, gradient clipping 1.0, at most 80 epochs, early stopping on validation MAE (patience 12), seed 20261215. The checkpoint with the lowest validation MAE was kept, and the test participants were not used for model selection. Neither model was retrained or fine-tuned at another rate. Both are evaluated at all four rates with their own fixed checkpoint, on the same test windows, in the same order, with the same targets. The compact model's script confirmed that the saved reference checkpoint reproduced its stored predictions (maximum difference 0.00005 points) before the compact model was trained.

## E. Results

**Evaluation metrics.** The task is regression, so classification metrics (accuracy, F1) are not used.

| Metric | Definition | How to read it |
|---|---|---|
| MAE | Mean of $\lvert \text{prediction} - \text{formula Focus} \rvert$, in Focus points | Typical size of the error; lower is better |
| RMSE | Square root of the mean squared error, in Focus points | Like MAE but penalises large errors more |
| Pearson r | Linear correlation between prediction and formula Focus | Agreement in pattern; ignores offset and scale |
| Spearman ρ | Rank correlation | Agreement in ordering |
| R² | $1 - \dfrac{\sum (\text{error})^2}{\sum (\text{formula Focus} - \text{its mean})^2}$ | 0 means no better than always predicting the test mean; negative is worse |
| Bias | Mean of (prediction − formula Focus) | Systematic over-prediction (+) or under-prediction (−) |
| Prediction change vs 160 Hz | Mean of $\lvert \text{prediction at rate} - \text{prediction at 160 Hz} \rvert$ for the same window | Sensitivity of the model to the input sampling rate |
| Participant MAE | MAE per test participant, summarised as mean ± SD | Consistency across people |
| Bland–Altman limits | Bias ± 1.96 × SD of the errors | Range containing about 95 % of the errors |
| Bootstrap interval | 95 % interval from 2,000 resamples of test participants | Uncertainty with only nine participants |

All values are on the 4,851 test windows from 9 participants. MAE and RMSE are in Focus points (0–100 scale); bias is mean(prediction − formula Focus). "Prediction change" is the mean absolute difference between a window's prediction at that rate and at 160 Hz. Participant MAE is the mean ± SD across the nine test participants. The "constant guess" always predicts the training-set median Focus.

| Model | Rate (Hz) | MAE | RMSE | Pearson r | Spearman ρ | R² | Bias | Prediction change vs 160 Hz | Participant MAE |
|---|---|---|---|---|---|---|---|---|---|
| Reference | 160 | 21.54 | 27.06 | 0.33 | 0.33 | -0.07 | -4.60 | – | 23.4 ± 13.8 |
| Reference | 100 | 21.92 | 27.42 | 0.35 | 0.33 | -0.10 | -4.97 | 5.03 | 23.7 ± 13.1 |
| Reference | 80 | 22.17 | 27.86 | 0.34 | 0.33 | -0.13 | -5.50 | 6.52 | 23.9 ± 13.3 |
| Reference | 320 | 23.82 | 29.33 | 0.26 | 0.24 | -0.26 | -6.79 | 8.85 | 25.7 ± 13.8 |
| Compact | 160 | 21.22 | 26.36 | 0.39 | 0.36 | -0.02 | -6.76 | – | 22.8 ± 12.3 |
| Compact | 100 | 21.19 | 26.07 | 0.39 | 0.36 | 0.01 | -4.06 | 3.11 | 22.7 ± 10.9 |
| Compact | 80 | 21.12 | 25.98 | 0.38 | 0.36 | 0.01 | -2.90 | 4.37 | 22.6 ± 10.4 |
| Compact | 320 | 22.60 | 27.94 | 0.37 | 0.30 | -0.14 | -10.79 | 4.74 | 24.4 ± 13.6 |
| Constant guess (training median) | – | 24.22 | 28.48 | – | – | -0.18 | -11.25 | – | 24.5 ± 10.1 |

**Change in MAE relative to 160 Hz, and paired difference between models.** Intervals are 95 % bootstrap intervals over test participants (2,000 resamples). In the last column a negative value means the compact model has the lower MAE.

| Rate | Reference: MAE − MAE(160 Hz) | Compact: MAE − MAE(160 Hz) | Compact − reference MAE |
|---|---|---|---|
| 160 Hz | – | – | -0.32 (-3.45, +2.24) |
| 100 Hz | +0.37 (-2.45, +2.64) | -0.04 (-1.27, +1.39) | -0.73 (-1.99, +0.24) |
| 80 Hz | +0.63 (-3.11, +3.58) | -0.10 (-1.75, +1.80) | -1.05 (-2.81, +0.57) |
| 320 Hz | +2.28 (-1.47, +6.50) | +1.38 (+0.28, +2.56) | -1.22 (-7.16, +4.26) |

Further outputs: per-rate bootstrap intervals, Bland–Altman limits and within-participant correlations in [`metrics_by_rate.csv`](metrics_by_rate.csv) and [`metrics_by_rate_compact.csv`](compact/metrics_by_rate_compact.csv); per-participant results in [`metrics_per_participant.csv`](metrics_per_participant.csv) and [`metrics_per_participant_compact.csv`](compact/metrics_per_participant_compact.csv); the side-by-side table in [`comparison_by_rate.csv`](compact/comparison_by_rate.csv). In the CSV files and some figure legends the reference model is labelled "original".

**Figure 1. Learning curves.** [`compare1_learning_curves.png`](compact/figures/compare1_learning_curves.png)

![Learning curves of both models](compact/figures/compare1_learning_curves.png)

Training loss falls steadily in both models, while validation loss stops improving early. The reference model's validation loss is lowest at epoch 1; the compact model's is lowest at epoch 5. Training loss is measured with dropout active.

**Figure 2. MAE and prediction change by sampling rate.** [`compare2_mae_and_stability.png`](compact/figures/compare2_mae_and_stability.png)

![MAE and prediction change across sampling rates](compact/figures/compare2_mae_and_stability.png)

Left: MAE of both models stays below the constant guess (dashed line) at every rate and is highest at 320 Hz. Right: the compact model's predictions change less than the reference model's at every altered rate.

**Figure 3. Per-participant MAE.** [`compare3_per_participant_mae.png`](compact/figures/compare3_per_participant_mae.png)

![Per-participant MAE of both models at each rate](compact/figures/compare3_per_participant_mae.png)

Error varies strongly between participants; participant S084 has by far the highest MAE for both models at every rate.

**Figure 4. Formula Focus against predicted Focus** (density of test windows; dashed line = perfect agreement). Reference: [`figures/fig2_actual_vs_predicted.png`](figures/fig2_actual_vs_predicted.png). Compact: [`compact/figures/fig2_actual_vs_predicted.png`](compact/figures/fig2_actual_vs_predicted.png).

![Reference model: formula vs predicted Focus](figures/fig2_actual_vs_predicted.png)

![Compact model: formula vs predicted Focus](compact/figures/fig2_actual_vs_predicted.png)

Predictions spread over a narrower range than the formula scores (prediction SD about 18 against 26 points at 160 Hz; the formula reaches 99 while predictions stay below 93), and the relationship between the two is loose at every rate. The training curves, error distributions, Bland–Altman plots and per-participant plots of each model are in the same figure folders.

## F. Interpretation of findings

**Finding 1: effect of sampling rate on prediction error.** Aggregate MAE changes little between 160, 100 and 80 Hz. For the reference model it rises by 0.37 and 0.63 points at 100 and 80 Hz; for the compact model it changes by -0.04 and -0.10. All four intervals include zero. At 320 Hz both models have a higher MAE than at 160 Hz (+2.28 and +1.38 points), but the interval excludes zero only for the compact model (+0.28 to +2.56). With nine test participants and intervals this wide, the data neither show that the rates differ nor establish that they are equivalent. The compact model's slightly lower MAE at 100 and 80 Hz should not be read as a benefit of downsampling: its predictions shift upward by 2.7 and 3.9 points on average (bias -6.76 to -4.06 and -2.90), which happens to offset part of its negative bias.

**Finding 2: effect on individual predictions.** For the same windows, the reference model's predictions differ from its 160 Hz predictions by 5.0, 6.5 and 8.8 Focus points on average at 100, 80 and 320 Hz. The compact model's changes are 3.1, 4.4 and 4.7. The compact model therefore shows smaller prediction shifts in all three altered-rate conditions, which suggests that a smaller model may be less sensitive to the input sampling rate in this setting. It does not eliminate the sensitivity: shifts of 3–5 points remain, against a Focus SD of 26.2 across the test windows. The two models also respond differently. The reference model's average signed shifts are small (-0.4, -0.9, -2.2 points) compared with its absolute changes, so its changes are mostly window-to-window scatter. The compact model's signed shifts (+2.7, +3.9, -4.0) account for most of its absolute changes, so its changes are largely a systematic offset. Because the reference checkpoint comes from epoch 1, the difference may also reflect training state and not capacity alone; one seed per model cannot separate these.

**Finding 3: model capacity and generalisation.** The compact model has 6,721 parameters against 54,849. Its best validation MAE is 21.39 at epoch 5, compared with 20.01 at epoch 1 for the reference model, so validation performance did not improve. Its validation loss is also higher at its best epoch (95.2 against 88.4). The compact model overfits more slowly: at epoch 13 the validation-minus-training loss gap is 15.9 against 33.4 for the reference model, but by its last epoch (17) the compact gap is 33.3, similar to the reference value at epoch 13. On the test set its MAE is 0.32–1.22 points lower than the reference at each rate, but every paired interval includes zero. The evidence therefore does not establish a clear improvement in generalisation.

**Finding 4: overall predictive performance.** Both models show some ability to follow within-participant Focus variation: the median within-participant correlation at 160 Hz is 0.55 for the reference and 0.51 for the compact model, with participant values ranging from 0.31 to 0.87 and 0.14 to 0.88. Absolute errors remain large, however. MAE at 160 Hz is 21.5 and 21.2 points against 24.2 for the constant guess; the pooled correlation is 0.33 and 0.39; R² is -0.07 and -0.02 (not better than predicting the test-set mean); and the 95 % Bland–Altman limits of agreement span -57 to +48 points (reference) and -57 to +43 (compact). Per-participant mean bias at 160 Hz ranges from -56.9 to 25.4 (reference) and -53.4 to 17.6 points (compact), so a large share of the error is a participant-level offset, which is plausible because the target is defined relative to a personal baseline that the model never sees (an interpretation that was not tested). Participant S084 has a bias near −57 points (reference) and an MAE higher than the constant guess. The results therefore give useful evidence about how model predictions respond to resampling, but they do not establish accurate Focus prediction or sampling-rate equivalence.

## G. Limitations

- **The target is a proxy.** Formula-derived Focus is not independently validated psychological ground truth. The experiment measures how well the LSTMs imitate the formula, not how well they measure attention.
- **Formula transfer.** The formula was developed for a BrainLink Dual headset at about 240 Hz. Its use on PhysioNet EEGMMIDB is an exploratory transfer, so the label itself may behave differently here.
- **Calibration-assisted evaluation.** Each test participant's labels are defined by their own R01 resting recording. The LSTM receives no baseline information, which limits what it can learn about the absolute level of a participant's score.
- **Small test set.** Only nine participants are in the test split (S084 alone has a large influence), so the intervals are wide and small effects of sampling rate cannot be detected or excluded. The test participants were also used to report the reference model before the compact model was added.
- **320 Hz is interpolation.** It adds no physiological information; it changes only the sample spacing seen by the LSTM, so differences at 320 Hz reflect the model's dependence on sample spacing.
- **80 Hz cannot represent frequencies above 40 Hz,** so part of the 30–45 Hz gamma band used by the label is absent from the model input at that rate.
- **One seed and one split.** Differences between the two models are within what a different seed or split could change, and the study cannot separate model capacity from training variability.
- **Weak predictions.** Because predictive performance is low, small prediction changes across rates are hard to interpret: a model that captures little of the target can appear stable. This limits the strength of any conclusion about sampling-rate robustness.

## H. Conclusion

The two LSTM configurations show that sampling-rate changes affect individual Focus predictions, although aggregate errors change relatively little at 100 and 80 Hz. The compact LSTM exhibits smaller prediction shifts across altered sampling rates. However, limited predictive performance and the small test-participant sample prevent a definitive conclusion about sampling-rate equivalence.
