# Experiment 3: sampling-rate robustness of LSTM Focus models

## 1. Objective

**Can an LSTM trained on raw 160 Hz EEG keep its Focus predictions when the same EEG windows are supplied at 100, 80 and 320 Hz?**

Two LSTM configurations are studied:

- **LSTM 1:** two LSTM layers, 64 hidden units
- **LSTM 2:** one LSTM layer, 32 hidden units

LSTM 2 was added to examine whether reducing model size affects generalisation and the sensitivity of predictions to the input sampling rate. Both models use the same input, target, training procedure, data split and evaluation, so differences between them are attributable to model size (with the caveats in section 8).

**Experimental workflow**

1. Obtain native 160 Hz EEG recordings from PhysioNet EEGMMIDB.
2. Use the two forehead channels, Fp1 and Fp2, as the raw model input.
3. Calculate a formula-derived Focus target for every 4 s window from eight CalmSync features. The features generate the target only; they are not model inputs.
4. Train LSTM 1 and LSTM 2 independently on the native 160 Hz windows.
5. Prepare matching versions of the same windows at 100, 80 and 320 Hz.
6. Evaluate each trained model at all four rates, without retraining or fine-tuning.
7. Compare prediction errors and changes in predictions across rates and between the two models.

## 2. Dataset and experimental setup

| Item | Setting |
|---|---|
| Dataset | PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) v1.0.0, native sampling rate 160 Hz |
| Model input | Raw Fp1 and Fp2 only (tensor: batch × time steps × 2 channels) |
| Baseline recording | Run R01 (rest, eyes open) of each participant |
| Supervised recordings | Runs R03–R14. Only the EEG is used; motor-task labels are never used as targets |
| Windows | 4 s length, 2 s step; the first and last 2 s of each recording are excluded |
| Participants | 109 requested; 64 included. Excluded: 43 with fewer than 10 clean baseline windows, 2 with fewer than 20 usable task windows |
| Usable data | 739 recordings; 26,437 of 44,748 candidate windows passed quality control |
| Split (by participant, seed 20261215) | Train: 45 participants (15,853 windows). Validation: 10 (5,733). Test: 9 (4,851) |
| Test participants | S038, S040, S042, S047, S051, S058, S080, S084, S107 |

The split is by participant, never by window: all windows of a participant, at every sampling rate, belong to the same split. This prevents leakage, because windows overlap by 50 % and EEG is strongly person-specific. Participant lists and window counts are in [`participants.csv`](participants.csv) and [`paired_manifest.csv.gz`](paired_manifest.csv.gz).

**Preprocessing and quality control.** The EDF files are already in µV, so no counts conversion is applied (the BrainLink counts-to-µV conversion in the formula reference does not apply to this dataset). Each recording is filtered once at 160 Hz, zero-phase, before any resampling: notch at 50 Hz and 60 Hz (Q = 30), Butterworth order-4 high-pass at 0.5 Hz and low-pass at 45 Hz. A third-order polynomial is removed from every window and channel. Windows are rejected if peak-to-peak amplitude exceeds 400 µV, if a channel is flat or contains an identical-value run of 0.1 s or more, or if a feature is non-finite. This decision is made on the 160 Hz window and applied to all rates. A 60 Hz notch was added to the 50 Hz notch of the formula reference because EEGMMIDB was recorded under 60 Hz mains.

## 3. Focus target generation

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


## 4. LSTM architecture and training

### What an LSTM does

A long short-term memory network (LSTM) is a recurrent neural network: it reads a sequence one time step at a time and carries a memory of what it has seen. EEG is a time sequence, so an LSTM can learn temporal patterns directly from the raw signal without hand-crafted features. Here the input at each time step is the pair of values from the two channels, Fp1 and Fp2. After reading a four-second window, the network produces one number: the predicted Focus score for that window.

Two settings define the size of an LSTM:

- **Hidden units** set the size of the network's internal representation (its memory) at each time step. More units can represent more complex patterns but have more parameters to fit.
- **Layers** add depth. In a two-layer LSTM the second layer processes the sequence of representations produced by the first layer.

### The two configurations

| Model | Architecture | Trainable parameters | Meaning |
|---|---|---|---|
| LSTM 1 | 2 layers, 64 hidden units | 54,849 | Larger, deeper configuration |
| LSTM 2 | 1 layer, 32 hidden units | 6,721 | Smaller, simpler configuration |

Both use the same input (raw Fp1/Fp2), prediction objective and evaluation procedure. Neither is presumed to be better: the comparison asks only how model size affects generalisation and sensitivity to the input sampling rate.

Both share the same output stage: the LSTM's hidden states are summarised over time by their mean and standard deviation, passed through dropout (0.2), a 32-unit linear layer with ReLU, and a final linear layer whose output is scaled to 0–100 with a sigmoid. Summarising over time lets one network accept windows of any length. LSTM 1 also applies dropout 0.2 between its two layers (a single-layer LSTM has no between-layer dropout).

### Training

Each model was trained independently, using only the 160 Hz training windows, with identical settings: Adam optimiser (learning rate 0.001, weight decay 0.0001), Huber loss (δ = 5), batch size 128, gradient clipping 1.0, at most 80 epochs, early stopping on validation MAE (patience 12) and seed 20261215. One mean and one standard deviation per channel, fitted on the 160 Hz training windows, normalise the input at every rate. The checkpoint with the lowest validation MAE was kept; test participants were not used for model selection and no hyperparameter search was performed.

| | LSTM 1 | LSTM 2 |
|---|---|---|
| Best validation MAE (Focus points) | 20.01 | 21.39 |
| Selected epoch | 1 | 5 |
| Epochs run before early stopping | 13 | 17 |

Before LSTM 2 was trained, the saved LSTM 1 checkpoint was confirmed to reproduce its stored test predictions (maximum difference 0.00005 points), which verifies that LSTM 2 was evaluated on identical windows and targets.

## 5. Sampling-rate evaluation

All four versions of each window are derived from the same filtered 160 Hz signal and cut at identical start times, so every test window exists at every rate and carries the same target.

| Rate | Samples per 4 s window | Derivation |
|---|---|---|
| 160 Hz | 640 | Filtered original signal |
| 100 Hz | 400 | Polyphase resampling with a Kaiser anti-aliasing FIR (flat to 40 Hz, at least 60 dB attenuation from 50 Hz) |
| 80 Hz | 320 | Same method (flat to 32 Hz, at least 60 dB from 40 Hz) |
| 320 Hz | 1280 | Polyphase 2× interpolation with an anti-imaging FIR (flat to 64 Hz, at least 60 dB from 80 Hz) |

Windows are not resized to a common length: each rate is fed to the LSTM at its own length, so the number of time steps differs between rates. Each trained model is applied unchanged to all four versions; neither model is retrained or fine-tuned at another rate. The Focus target of every window is the value computed from the native 160 Hz signal (section 3), so the target does not change with the input rate.

## 6. Results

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

All values are on the 4,851 test windows from 9 participants. Units: MAE, RMSE, bias and prediction change are in Focus points (0–100 scale); R² and correlations are unitless. "Prediction change" is the mean absolute difference between a window's prediction at that rate and its prediction at 160 Hz. The "constant guess" always predicts the training-set median Focus. "Rate" is the sampling rate of the input given to the trained model.

**Table 1. Test results for LSTM 1 (2 layers, 64 units) and LSTM 2 (1 layer, 32 units).**

| Model | Rate (Hz) | MAE | RMSE | Pearson r | Spearman ρ | R² | Bias | Prediction change vs 160 Hz |
|---|---|---|---|---|---|---|---|---|
| LSTM 1 | 160 | 21.54 | 27.06 | 0.33 | 0.33 | -0.07 | -4.60 | – |
| LSTM 1 | 100 | 21.92 | 27.42 | 0.35 | 0.33 | -0.10 | -4.97 | 5.03 |
| LSTM 1 | 80 | 22.17 | 27.86 | 0.34 | 0.33 | -0.13 | -5.50 | 6.52 |
| LSTM 1 | 320 | 23.82 | 29.33 | 0.26 | 0.24 | -0.26 | -6.79 | 8.85 |
| LSTM 2 | 160 | 21.22 | 26.36 | 0.39 | 0.36 | -0.02 | -6.76 | – |
| LSTM 2 | 100 | 21.19 | 26.07 | 0.39 | 0.36 | 0.01 | -4.06 | 3.11 |
| LSTM 2 | 80 | 21.12 | 25.98 | 0.38 | 0.36 | 0.01 | -2.90 | 4.37 |
| LSTM 2 | 320 | 22.60 | 27.94 | 0.37 | 0.30 | -0.14 | -10.79 | 4.74 |
| Constant guess | – | 24.22 | 28.48 | – | – | -0.18 | -11.25 | – |

**Table 2. Participant-level MAE** (Focus points; mean ± SD across the nine test participants).

| Rate | LSTM 1 | LSTM 2 |
|---|---|---|
| 160 Hz | 23.4 ± 13.8 | 22.8 ± 12.3 |
| 100 Hz | 23.7 ± 13.1 | 22.7 ± 10.9 |
| 80 Hz | 23.9 ± 13.3 | 22.6 ± 10.4 |
| 320 Hz | 25.7 ± 13.8 | 24.4 ± 13.6 |

**Table 3. Change in MAE relative to 160 Hz, and difference between the models.** Values are Focus points with 95 % bootstrap intervals over test participants (2,000 resamples). In the last column a negative value means LSTM 2 has the lower MAE.

| Rate | LSTM 1: MAE − MAE(160 Hz) | LSTM 2: MAE − MAE(160 Hz) | LSTM 2 − LSTM 1 MAE |
|---|---|---|---|
| 160 Hz | – | – | -0.32 (-3.45, +2.24) |
| 100 Hz | +0.37 (-2.45, +2.64) | -0.04 (-1.27, +1.39) | -0.73 (-1.99, +0.24) |
| 80 Hz | +0.63 (-3.11, +3.58) | -0.10 (-1.75, +1.80) | -1.05 (-2.81, +0.57) |
| 320 Hz | +2.28 (-1.47, +6.50) | +1.38 (+0.28, +2.56) | -1.22 (-7.16, +4.26) |

Further outputs (bootstrap intervals per rate, Bland–Altman limits, within-participant correlations, per-participant results) are in the CSV files listed in section 10.

**Figure 1. Learning curves.**

![Training and validation loss of LSTM 1 and LSTM 2](compact/figures/compare1_learning_curves.png)

Training loss falls steadily in both models, while validation loss stops improving early. LSTM 1's validation loss is lowest at epoch 1; LSTM 2's is lowest at epoch 5. Training loss is measured with dropout active.

**Figure 2. MAE and prediction change by input sampling rate.**

![Test MAE and prediction change at each sampling rate for LSTM 1 and LSTM 2](compact/figures/compare2_mae_and_stability.png)

Left: both models stay below the constant guess (dashed line) at every rate, and MAE is highest at 320 Hz. Right: LSTM 2's predictions change less than LSTM 1's at every altered rate.

**Figure 3. MAE for each test participant.**

![Per-participant test MAE of LSTM 1 and LSTM 2 at each sampling rate](compact/figures/compare3_per_participant_mae.png)

Error varies strongly between participants; participant S084 has by far the highest MAE for both models at every rate.

**Figure 4. Predicted against formula Focus** (density of test windows; the dashed line marks perfect agreement), for LSTM 1 and then LSTM 2.

![LSTM 1: predicted vs formula Focus](figures/fig2_actual_vs_predicted.png)

![LSTM 2: predicted vs formula Focus](compact/figures/fig2_actual_vs_predicted.png)

Predictions spread over a narrower range than the formula scores (prediction SD about 18 against 26 points at 160 Hz; the formula reaches 99 while predictions stay below 93), and the relationship between the two is loose at every rate. The error distributions, Bland–Altman plots and other per-model plots are in the same figure folders.

## 7. Interpretation of findings

**Sampling-rate effect.** Aggregate MAE changes little between 160, 100 and 80 Hz. For LSTM 1 it rises by 0.37 and 0.63 points at 100 and 80 Hz; for LSTM 2 it changes by -0.04 and -0.10. All four intervals include zero. At 320 Hz both models have a higher MAE than at 160 Hz (+2.28 and +1.38 points), but the interval excludes zero only for LSTM 2 (+0.28 to +2.56). With nine test participants and intervals this wide, the data neither show that the rates differ nor establish that they are equivalent. LSTM 2's slightly lower MAE at 100 and 80 Hz should not be read as a benefit of downsampling: its predictions shift upward by 2.7 and 3.9 points on average (bias -6.76 to -4.06 and -2.90), which happens to offset part of its negative bias.

**Individual prediction stability.** For the same windows, LSTM 1's predictions differ from its 160 Hz predictions by 5.0, 6.5, 8.8 Focus points on average at 100, 80 and 320 Hz. LSTM 2's changes are 3.1, 4.4, 4.7. LSTM 2 therefore has smaller prediction changes in all three altered-rate conditions, which suggests that the smaller architecture is less sensitive to the input sampling rate in this particular experiment. It does not eliminate the sensitivity: changes of 3–5 points remain, against a Focus SD of 26.2 across the test windows. The two models also respond differently. LSTM 1's average signed shifts (-0.4, -0.9, -2.2 points) are small compared with its absolute changes, so its changes are mostly window-to-window scatter. LSTM 2's signed shifts (+2.7, +3.9, -4.0) account for most of its absolute changes, so its changes are largely a systematic offset. Because LSTM 1's checkpoint comes from epoch 1, the difference may also reflect training state and not size alone; one seed per model cannot separate these.

**Model architecture comparison.** LSTM 2 has 6,721 parameters against 54,849 for LSTM 1. Its best validation MAE is 21.39 at epoch 5, compared with 20.01 at epoch 1, so validation performance did not improve, and its validation loss is also higher at its best epoch (95.2 against 88.4). LSTM 2 overfits more slowly: at epoch 13 the validation-minus-training loss gap is 15.9 against 33.4 for LSTM 1, but by its last epoch (17) its gap is 33.3, similar to LSTM 1's at epoch 13. On the test set LSTM 2's MAE is 0.32–1.22 points lower at each rate, but every paired interval in Table 3 includes zero. The evidence therefore does not establish a statistically clear improvement in either performance or generalisation.

**Predictive performance and what it limits.** Both models show some ability to follow within-participant Focus variation: the median within-participant correlation at 160 Hz is 0.55 for LSTM 1 and 0.51 for LSTM 2, with participant values from 0.31 to 0.87 and 0.14 to 0.88. Absolute errors remain large, however. MAE at 160 Hz is 21.5 and 21.2 points against 24.2 for the constant guess; the pooled correlation is 0.33 and 0.39; R² is -0.07 and -0.02 (not better than predicting the test-set mean); and the 95 % Bland–Altman limits of agreement span -57 to +48 points (LSTM 1) and -57 to +43 (LSTM 2). Per-participant mean bias at 160 Hz ranges from -56.9 to 25.4 (LSTM 1) and -53.4 to 17.6 points (LSTM 2), so a large share of the error is a participant-level offset. This is plausible because the target is defined relative to a personal baseline that the models never see (an interpretation that was not tested). Participant S084 has a bias near −57 points (LSTM 1) and an MAE higher than the constant guess. Because the predictions capture only a small part of the target, small changes across sampling rates are hard to interpret, and a model that captures little can look stable without being accurate.

**Overall interpretation.** The experiment suggests that model architecture influences how predictions respond to resampling. However, neither model provides sufficient evidence to establish sampling-rate equivalence.

## 8. Limitations

- **The target is a proxy.** Formula-derived Focus is not independently validated psychological ground truth. The experiment measures how well the LSTMs imitate the formula, not how well they measure attention.
- **Formula transfer.** The formula was developed for a BrainLink Dual headset at about 240 Hz. Its use on PhysioNet EEGMMIDB is an exploratory transfer, so the label itself may behave differently here.
- **Calibration-assisted evaluation.** Each test participant's labels are defined by their own R01 resting recording. The LSTMs receive no baseline information, which limits what they can learn about the absolute level of a participant's score.
- **Small test set.** Only nine participants are in the test split (S084 alone has a large influence), so the intervals are wide and small effects of sampling rate cannot be detected or excluded. The test participants were also used to report LSTM 1 before LSTM 2 was added.
- **320 Hz is interpolation.** It adds no physiological information; it changes only the sample spacing seen by the LSTM, so differences at 320 Hz reflect the model's dependence on sample spacing.
- **80 Hz cannot represent frequencies above 40 Hz,** so part of the 30–45 Hz gamma band used by the label is absent from the model input at that rate.
- **One seed and one split.** Differences between the two models are within what a different seed or split could change, and the study cannot separate model size from training variability.
- **Limited predictive performance.** Because the predictions capture little of the target, small prediction changes across rates are hard to interpret. This limits the strength of any conclusion about sampling-rate robustness.

## 9. Conclusion

The two LSTM configurations show that sampling-rate changes affect individual Focus predictions, although aggregate errors change relatively little at 100 and 80 Hz. LSTM 2 exhibits smaller prediction shifts across altered sampling rates. However, limited predictive performance and the small test-participant sample prevent a definitive conclusion about sampling-rate equivalence.

## 10. Reproduction instructions

Run from `experiments/experiment-03-focus-lstm-cross-rate/`:

```bash
pip install -r ../../requirements.txt torch joblib pandas scipy
export PYTHONPATH=src
python -m focus_lstm.run all                                        # download, labels, train and evaluate LSTM 1
python -m focus_lstm.compact --orig results --out results/compact   # train and evaluate LSTM 2 (reads results/ without changing it)
(cd tests && python -m pytest -q .)
```

The reported runs used a Tesla T4 on Google Colab (Python 3.13, PyTorch 2.14.1; see [`environment.json`](environment.json)). The EEG recordings are downloaded from PhysioNet and are not stored in the repository.

**Where the results are.** File names were kept unchanged; in them LSTM 1 is unlabelled or called "original", and LSTM 2 is called "compact".

| Content | LSTM 1 | LSTM 2 |
|---|---|---|
| Checkpoint | [`checkpoint_160hz.pt`](checkpoint_160hz.pt) | [`compact/checkpoint_compact_160hz.pt`](compact/checkpoint_compact_160hz.pt) |
| Training history | [`training_history.csv`](training_history.csv) | [`compact/training_history_compact.csv`](compact/training_history_compact.csv) |
| Test predictions | [`predictions_test.csv.gz`](predictions_test.csv.gz) | [`compact/predictions_test_compact.csv.gz`](compact/predictions_test_compact.csv.gz) |
| Metrics by rate | [`metrics_by_rate.csv`](metrics_by_rate.csv) | [`compact/metrics_by_rate_compact.csv`](compact/metrics_by_rate_compact.csv) |
| Metrics per participant | [`metrics_per_participant.csv`](metrics_per_participant.csv) | [`compact/metrics_per_participant_compact.csv`](compact/metrics_per_participant_compact.csv) |
| Figures | [`figures/`](figures) | [`compact/figures/`](compact/figures) |

Side-by-side comparison: [`compact/comparison_by_rate.csv`](compact/comparison_by_rate.csv) (the `model` column reads "original" for LSTM 1 and "compact" for LSTM 2), [`compact/comparison_paired_mae.csv`](compact/comparison_paired_mae.csv) and [`compact/comparison_summary.json`](compact/comparison_summary.json). Labels, baseline statistics and manifests are shared by both models: [`labels.csv.gz`](labels.csv.gz), [`baseline_statistics.csv`](baseline_statistics.csv), [`paired_manifest.csv.gz`](paired_manifest.csv.gz), [`participants.csv`](participants.csv).
