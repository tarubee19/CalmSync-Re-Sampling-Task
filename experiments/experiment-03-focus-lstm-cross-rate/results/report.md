# Experiment 3: does an LSTM trained on 160 Hz EEG keep its Focus predictions at 100, 80 and 320 Hz?

## Answer
- **The model is weak, so the accuracy comparison is inconclusive.** At 160 Hz its MAE is 21.5 Focus points against 24.2 for a constant (training-median) guess, on 9 test participants. The confidence intervals overlap widely and R² is below zero.
- **Average error changes little with sampling rate:** MAE +0.4 (100 Hz), +0.6 (80 Hz), +2.3 (320 Hz) relative to 160 Hz. All three intervals include zero.
- **Individual predictions do move:** by 5.0, 6.5 and 8.8 points on average (100, 80, 320 Hz) for the very same windows. This is the clearest rate effect measured.
- **It follows changes within a person better than a person's level:** median within-participant Pearson r is 0.55 at 160 Hz, while the offset for a single participant ranges from -57 to +25 points.

| Metric (same checkpoint, same 4,851 windows) | 160 Hz | 100 Hz | 80 Hz | 320 Hz | Train median |
|---|---|---|---|---|---|
| MAE | 21.55 | 21.92 | 22.17 | 23.82 | 24.22 |
| MAE 95 % CI | 16.9–28.5 | 17.8–28.3 | 17.7–28.7 | 17.8–31.8 | 18.2–31.4 |
| RMSE | 27.07 | 27.42 | 27.86 | 29.33 | 28.48 |
| Pearson r | 0.33 | 0.35 | 0.34 | 0.26 | n/a |
| Spearman ρ | 0.33 | 0.33 | 0.33 | 0.24 | n/a |
| R² | -0.07 | -0.10 | -0.13 | -0.26 | -0.19 |
| Bias (predicted − formula) | -4.6 | -5.0 | -5.5 | -6.8 | -11.3 |
| Bland–Altman limits | -56.9, 47.7 | -57.8, 47.9 | -59.0, 48.0 | -62.7, 49.1 | -62.5, 40.0 |
| MAE − MAE at 160 Hz (95 % CI) | 0 | 0.37 (-2.5, 2.6) | 0.63 (-3.1, 3.6) | 2.28 (-1.5, 6.5) | 2.68 (-3.3, 8.9) |
| Mean prediction change vs 160 Hz | 0 | 5.0 | 6.5 | 8.8 | n/a |
| Participant MAE, mean ± SD | 23.4 ± 13.8 | 23.7 ± 13.1 | 23.9 ± 13.3 | 25.7 ± 13.8 | 24.5 ± 10.1 |
| Median within-participant r | 0.55 | 0.54 | 0.48 | 0.51 | n/a |

Intervals are bootstraps over participants (2,000 draws). Full values: `metrics_by_rate.csv`, `metrics_per_participant.csv`; plots in `figures/`.

After removing each participant's own mean from both formula and prediction (a post-hoc diagnostic, not a primary metric), MAE is 12.9 / 13.3 / 13.7 / 13.6 against 15.0 for a constant.

## Research objective
Train one small LSTM on raw 160 Hz Fp1/Fp2 to predict formula-derived Focus, then apply the same checkpoint to the same held-out windows at 160, 100, 80 and 320 Hz.

## Dataset and participants
PhysioNet EEGMMIDB v1.0.0 (native 160 Hz). Baseline: run R01 (rest, eyes open). Supervised windows: runs R03–R14. Motor task labels are never used. 1,417 EDF files, SHA-256 verified.

| | |
|---|---|
| Participants requested / included | 109 / 64 |
| Excluded | 43 with fewer than 10 clean baseline windows, 2 with fewer than 20 usable task windows |
| Usable recordings | 739 |
| Candidate / usable task windows | 44,748 / 26,437 |
| Focus mean, SD | 49.8, 29.7 (5th–95th percentile 5.7–95.7) |
| Median within-participant SD / SD of participant means | 20.2 / 20.0 |

Label variation was sufficient. The high exclusion rate comes mainly from the 1-minute baseline combined with the 400 µV artifact limit (median 13 clean baseline windows across all participants).

**Split (by participant, seed 20261215):** 45 train (15,853 windows), 10 validation (5,733), 9 test (4,851).
- Test: S038 S040 S042 S047 S051 S058 S080 S084 S107
- Validation: S005 S029 S033 S041 S050 S063 S072 S074 S098 S101
- Train: the other 45 included participants (see `participants.csv`)

## Exact Focus formula
For each feature f: `z_f = clip((f − median_base) / (1.4826·MAD_base), −5, +5)`. The signs of z for TBR, MWI, alpha and theta are flipped, then

`LDA = 0.436 z_EI + 0.367 z_TBR − 0.206 z_MWI − 0.206 z_alpha − 0.513 z_beta + 0.013 z_theta + 0.173 z_specEnt + 0.153 z_waveEnt`, `Focus = 100·sigmoid(LDA)`.

EI = β/(α+θ); TBR = θ/β; MWI = relθ/relα; α, β, θ are powers averaged over Fp1 and Fp2. Bands (inclusive edges): delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, low beta 13–20, high beta 20–30, gamma 30–45 Hz; relative power is over 0.5–45 Hz. Spectral entropy: normalised spectrum up to 45 Hz, mean of both channels. Wavelet entropy: Haar, 4 levels, Fp1 (as in the reference's Focus entry), normalised by log2(5). Welch: 1 s segments, 50 % overlap, trapezoid integration. A feature with zero baseline MAD gets z = 0 (this never occurred). A window with non-finite or zero band power is invalid.

## Label generation and baseline
Each window is labelled once, from the 160 Hz signal; that value is the target at all four rates (`labels.csv.gz`, `paired_manifest.csv.gz`). Baseline median and MAD come from each participant's clean R01 windows (`baseline_statistics.csv`). **Evaluation is calibration-assisted:** a test participant's R01 defines their labels. The LSTM receives no baseline information and only raw Fp1/Fp2; the eight features are never inputs.

## Preprocessing
EDF physical units are already µV (the BrainLink counts conversion is not applied). Zero-phase at 160 Hz, before resampling: notch 50 Hz and 60 Hz (Q 30), Butterworth order-4 high-pass 0.5 Hz and low-pass 45 Hz. 4 s windows, 2 s step, 2 s margin at each end; 3rd-order polynomial removed per window and channel. Rejected windows: peak-to-peak above 400 µV, flat signal, identical-value run of 0.1 s or more, invalid features. QC is decided at 160 Hz and applied to all rates.

## Sampling-rate conditions
| Rate | Samples per 4 s | Method |
|---|---|---|
| 160 Hz | 640 | filtered original |
| 100 Hz | 400 | polyphase, Kaiser FIR: flat to 40 Hz, 60 dB at 50 Hz |
| 80 Hz | 320 | polyphase, Kaiser FIR: flat to 32 Hz, 60 dB at 40 Hz |
| 320 Hz | 1280 | polyphase interpolation, flat to 64 Hz, 60 dB at 80 Hz |

## Model and training
LSTM, 2 layers, hidden 64, dropout 0.2; mean and SD pooling over time; head 32; sigmoid × 100. One mean and SD per channel, fitted on training windows and used unchanged at every rate. Trained on 160 Hz only: Adam (lr 0.001, weight decay 0.0001), Huber loss (delta 5), batch 128, early stopping on validation MAE (patience 12), seed 20261215. Tesla T4.

**The best checkpoint is from epoch 1** (validation MAE 20.0). Later epochs lowered training loss while validation error rose, so the model overfits participant-specific patterns (`figures/fig1_training_curves.png`). No tuning was done after test results were seen. No secondary same-rate models were trained.

## Deviations and choices
1. A 60 Hz notch was added to the specified 50 Hz one, because the recordings have US mains noise.
2. Baseline is eyes-open rest (R01), matching the eyes-open tasks; Experiment 2 used eyes-closed R02.
3. The reference's artifact gate needs motion sensors and gives no thresholds, so a simple amplitude and flat-signal check is used.
4. Wavelet entropy uses Fp1.

## Limitations
- Focus labels are formula-derived proxy targets, not independently validated psychological ground truth.
- The formula was developed for BrainLink Dual at about 240 Hz; applying it to PhysioNet EEGMMIDB is an exploratory transfer.
- Upsampling does not add physiological information.
- Lower sampling rates can remove information (at 80 Hz nothing above 40 Hz survives).
- This experiment measures model imitation of the supplied formula, not clinical or psychological validation.
- Only 9 test participants, so intervals are wide and small rate effects cannot be detected. One participant (S084, bias -57) has a large influence.
- One seed, one split, one architecture.
- Labels are relative to a short personal baseline that the model never sees. This probably explains much of the between-participant error (an interpretation, not tested).
- An LSTM works per sample, so prediction changes at other rates can reflect the model's dependence on sample spacing as well as signal content.

## Reproduce
Colab (T4): `notebooks/run_on_colab.ipynb`. Or, from the experiment folder:

```bash
pip install -r ../../requirements.txt torch joblib pandas scipy
PYTHONPATH=src python -m focus_lstm.run all          # download, build, train, evaluate
cd tests && python -m pytest -q .
```
The reported run used Python 3.13, NumPy 2.4.6, SciPy 1.16.3, PyTorch 2.14.1+cu130 (`environment.json`). Training saves `train_state.pt` every epoch and resumes from it.

---

## Additional compact LSTM comparison

Everything above this line is the reference model (2 layers, 64 units) and is unchanged. This section was added afterwards.

**Model.** One LSTM layer, 32 units, mean and SD pooling, the same head layout, 0–100 output. Dropout 0.2 acts in the head (a one-layer LSTM has no between-layer dropout). 6,721 parameters against 54,849. Same windows, labels, participant split, channel scaling, seed and training settings. One model was trained, with no hyperparameter search, on a Tesla T4.

**Data reuse.** The prepared arrays had not been saved, so the windows were re-cut from the task recordings of the 64 included participants using the existing paired manifest and preprocessing. No screening, QC or labelling was repeated, and checksums were not re-verified. Before training, the reference checkpoint reproduced its saved test predictions to within 0.00005 points.

### Answers
1. **Better performance?** Not demonstrably. Validation MAE got worse (21.39 at epoch 5, against 20.01 at epoch 1). Test MAE is 0.3 to 1.2 points lower at each rate, but every paired interval includes zero.
2. **Less overfitting?** Only partly. It overfits more slowly: at epoch 13 the validation-minus-training loss gap was 15.9, against 33.4. By its last epoch (17) the gap was 33.3, about the same as the reference at its last. At the selected checkpoints neither has a large gap (training / validation MAE: reference 21.69 / 20.01, compact 20.29 / 21.39).
3. **More stable across rates?** Its predictions move less: 3.1, 4.4 and 4.7 points on average at 100, 80 and 320 Hz, against 5.0, 6.5 and 8.8. They still shift systematically (mean +2.7, +3.9 and -4.0 points). At 320 Hz its MAE is 1.38 points worse than at 160 Hz (95 % CI 0.28 to 2.56).
4. **Same conclusions?** Yes. Both models are weak, lower rates change average error little, and 320 Hz is the worst condition.
5. **Does weak performance limit this?** Yes. A weak model can look stable without capturing Focus well, so this is not evidence of sampling-rate equivalence. The overall conclusion stays **inconclusive**.

The slightly lower compact MAE at 100 and 80 Hz than at 160 Hz is not an improvement from downsampling: its predictions shift upward, which offsets part of its negative bias.

### Results at each rate (reference / compact)
| Metric | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| MAE | 21.55 / 21.22 | 21.92 / 21.19 | 22.17 / 21.12 | 23.82 / 22.61 |
| RMSE | 27.07 / 26.36 | 27.42 / 26.07 | 27.86 / 25.98 | 29.33 / 27.94 |
| Pearson r | 0.33 / 0.39 | 0.35 / 0.39 | 0.34 / 0.39 | 0.26 / 0.37 |
| Spearman ρ | 0.33 / 0.36 | 0.33 / 0.36 | 0.33 / 0.36 | 0.24 / 0.30 |
| R² | -0.07 / -0.02 | -0.10 / 0.01 | -0.13 / 0.01 | -0.26 / -0.14 |
| Bias | -4.6 / -6.8 | -5.0 / -4.1 | -5.5 / -2.9 | -6.8 / -10.8 |
| Mean prediction change vs 160 Hz | 0 / 0 | 5.0 / 3.1 | 6.5 / 4.4 | 8.8 / 4.7 |
| Participant MAE, mean ± SD | 23.4±13.8 / 22.8±12.3 | 23.7±13.1 / 22.7±10.9 | 23.9±13.3 / 22.6±10.4 | 25.7±13.8 / 24.4±13.6 |
| Median within-participant r | 0.55 / 0.51 | 0.54 / 0.51 | 0.48 / 0.50 | 0.51 / 0.39 |
| Compact − reference MAE (95 % CI) | -0.32 (-3.4, 2.2) | -0.73 (-2.0, 0.2) | -1.05 (-2.8, 0.6) | -1.22 (-7.2, 4.3) |

The constant (training-median) guess has MAE 24.22 for both.

### Limits
Focus is a formula-derived proxy, not validated psychological ground truth. Evaluation is calibration-assisted. There are only nine test participants, and they had already been used to report the reference model. 320 Hz is interpolation, not higher-rate acquisition. 80 Hz cannot keep the 40–45 Hz range. One seed was used, and the intervals are not adjusted for multiple comparisons.

### Files and reproduction
Everything is in `results/compact/`: `checkpoint_compact_160hz.pt`, `training_history_compact.csv`, `predictions_test_compact.csv.gz`, `metrics_by_rate_compact.csv`, `metrics_per_participant_compact.csv`, `comparison_*`, `run_log_compact.txt` and `figures/`.

```bash
PYTHONPATH=src python -m focus_lstm.compact --orig results --out results/compact
cd tests && python -m pytest -q test_compact.py
```
