# CalmSync EEG Re-Sampling Research

## 1. Project objective

This project investigates and develops methods for making EEG models **robust to changes in sampling frequency**: a
model trained or developed on EEG at one sampling rate should give comparable results when it receives EEG at another
rate, as long as the input duration stays the same. For example, a model trained on 256 Hz EEG with a four-second input
window should ideally behave comparably when given 128 Hz data covering the same four seconds.

In practice the research asks how changes in EEG sampling rate affect the CalmSync feature pipeline, its scores and,
eventually, model predictions, and how the system can be made robust to them.

This matters because EEG hardware records at different rates, and a lower rate changes what the signal contains: the
highest representable frequency falls, anti-aliasing filters alter the spectrum, and any calculation that uses
high frequencies or sample counts can shift. Without knowing which parts of a pipeline are affected, the same model can
silently give different outputs on different devices.

## 2. Research scope and planned investigation

The research roadmap has four stages. **Experiment 1 (Section 3) covers stage 2. Experiments 2–5 and the augmented MLP experiment (Sections 8–12) are follow-up studies on PhysioNet EEG: upsampling, LSTM Focus prediction across sampling rates, calibrated comparison of published EEG models, and a two-stage MLP trained on augmented windows.** The other roadmap stages are planned and have not been performed.

| Stage | Investigation | Status |
|---|---|---|
| 1 | **Raw EEG signal comparison.** Original versus resampled signals: waveform and signal characteristics, preprocessing differences, signal quality and artefacts, frequency spectrum and frequency information loss, and the effects of filtering and anti-aliasing. | Planned |
| 2 | **Individual CalmSync features.** Which features change when the sampling frequency is reduced (listed below). | **Experiment 1 (completed, pilot)** |
| 3 | **Eight core CalmSync scores:** Focus, Productivity, Stress, Anxiety, Fatigue, Calmness, Relaxation, Pleasantness. Formula-based and model-predicted scores compared across sampling frequencies, wherever the required formulas, model implementations and reference outputs are available. | Planned |
| 4 | **Higher-level metrics and model robustness.** Downstream metrics (Cognitive Load, Resilience, CEI, Wellbeing, Readiness) and the broader question of whether an established pretrained EEG model keeps comparable behaviour when same-duration input is given at different sampling frequencies. | Planned |

**Features covered by Investigation 2.** The aim is to identify which stay stable, change systematically, degrade or
become unavailable at lower sampling frequencies.

* **Band powers:** Delta, Theta, Alpha, Beta, Low Beta, High Beta, Gamma.
* **Band ratios and derived spectral features:** EI, TBR, Arousal, MWI, Fatigue Ratio, Alpha Share, Theta/Alpha,
  Low/High Beta, High-Beta Share, Stress Index.
* **Other features:** FAA, Relative Band Powers, Spectral Entropy, Wavelet Entropy, RMS, Kurtosis, Hjorth Complexity,
  Coherence, Corrected Theta, Corrected Beta.
* **Session-level features:** res_theta, rTR_theta, rTR_alpha.

## 3. Completed: Experiment 1, CalmSync feature analysis using OpenNeuro ds004148

**Why a public dataset.** A suitable public dataset makes the analysis verifiable and reproducible by anyone. **Why ds004148.** It is openly licensed, recorded at a high rate that can be reduced
to every target rate, contains the CalmSync channels in every recording, covers rest and cognitive conditions, and has
three sessions per participant. Experiment 1 is a **pilot analysis of this larger public dataset**.

| | Full dataset | Used in Experiment 1 (pilot) |
|---|---|---|
| Dataset | OpenNeuro ds004148 v1.0.1, **CC0** | same |
| Participants | 60 | **10** (sub-01 to sub-10) |
| Sessions / conditions | 3 sessions, 5 conditions (eyes open, eyes closed, mental arithmetic, memory, music) | session 1, all 5 conditions |
| Channels / rate | 61 EEG channels, **500 Hz** | **Fp1 and Fp2** only, 500 Hz original |
| Recordings | 900, each approximately 300 s | **50** initially selected, of which **49 retained after quality control (QC)** |
| Analysed groups | | **40** eyes-closed/task recordings (primary), **9** eyes-open recordings (analysed separately) |

Sessions 2 and 3 of the same ten participants were used only for a separate test–retest comparison at 500 Hz (see the report).

**What we did.** We took the recordings originally sampled at 500 Hz and digitally resampled them to **242, 128, 100
and 80 Hz** with consistent preprocessing, anti-alias filtering and four-second windows with two-second steps. We
calculated each individual CalmSync feature at every rate and compared it with its original 500 Hz value. This was a
**feature-level investigation, not a pretrained-model evaluation.** The analysis uses the original CalmSync
frequency definitions (0.5–45 Hz); see the
[methodology](experiments/experiment-01-openeuro-ds004148-feature-analysis/methodology.md) and report.

## 4. Experiment 1: numerical results

Change from the 500 Hz value, original CalmSync definitions, eyes closed + tasks (40 recordings, 10 participants).
Values are relative changes (`%`) copied from
[`feature_comparison.csv`](experiments/experiment-01-openeuro-ds004148-feature-analysis/results/feature_comparison.csv).

| Sampling rate | Hjorth complexity change | Wavelet entropy change | Gamma power change |
|---|---|---|---|
| 242 Hz | −1.90 % | +61.31 % | +0.05 % |
| 128 Hz | −7.78 % | +116.37 % | +0.05 % |
| 100 Hz | −12.42 % | +134.00 % | −3.11 % (attenuated) |
| 80 Hz | −17.79 % | +147.04 % | unavailable |

Wavelet entropy at 80 Hz is classed as degraded; at the other rates it is changed. Gamma needs 30–45 Hz, which an 80 Hz recording (limit 40 Hz) cannot represent.

* **Most band powers and ratio-based features remained highly stable.** Band powers (Delta to Beta), band ratios and
  coherence changed by at most 0.07 % at every rate, and RMS by at most 0.56 %. FAA, kurtosis and corrected theta
  changed by less than 0.005 in their own units (absolute differences, not percentages).
* **Hjorth complexity showed a systematic, sampling-rate-dependent decrease**, because it is built from differences
  between neighbouring samples, whose size depends on the sampling interval.
* **Wavelet entropy changed substantially** because the physical frequency ranges represented by its four Haar
  levels change with the sampling rate.
* **Some original features requiring frequencies up to 45 Hz became unavailable at 80 Hz**, where the Nyquist limit
  is 40 Hz: gamma, corrected beta, relative band powers (delta, theta, alpha), MWI, high-beta share and
  spectral entropy.
* **At 100 Hz these features are computable but attenuated** (for example gamma −3.11 %, corrected beta shifted by an
  absolute +0.0226), because the anti-alias filter reduces the 40–45 Hz range.
* **Test–retest reference.** Comparing the resampling changes with the differences between two sessions of the same
  participants showed that for almost all features the resampling effect is much smaller (below 0.18 times the
  session-to-session difference). The exceptions are Hjorth complexity (0.14, 0.59, 0.97 and 1.44 times at 242, 128, 100
  and 80 Hz) and wavelet entropy (4.0 to 9.9 times).
* **res_theta, rTR_theta and rTR_alpha could not be evaluated** at any rate: the dataset has no rest recording after
  the tasks.

**Scope of the evidence.** Experiment 1 uses digital resampling of original 500 Hz recordings in a ten-participant
pilot. It does not establish equivalence with physical lower-sampling-rate EEG acquisition, and it does not validate
pretrained model predictions or any model-level robustness.

<p align="center"><img src="experiments/experiment-01-openeuro-ds004148-feature-analysis/figures/fig14_final_feature_changes.png" width="720" alt="Change of every CalmSync feature at 242, 128, 100 and 80 Hz relative to 500 Hz"></p>

**Experiment 1 documentation:**
[Full report](experiments/experiment-01-openeuro-ds004148-feature-analysis/report.md) ·
[Feature comparison CSV](experiments/experiment-01-openeuro-ds004148-feature-analysis/results/feature_comparison.csv) ·
[Dataset](experiments/experiment-01-openeuro-ds004148-feature-analysis/dataset.md) ·
[Methodology](experiments/experiment-01-openeuro-ds004148-feature-analysis/methodology.md) ·
[Feature definitions](experiments/experiment-01-openeuro-ds004148-feature-analysis/feature_definitions.md) ·
[QC report](experiments/experiment-01-openeuro-ds004148-feature-analysis/qc_report.md) ·
[Limitations](experiments/experiment-01-openeuro-ds004148-feature-analysis/limitations.md) ·
[Experiment README](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md) ·
[Reproducibility](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md#reproducing)

## 5. Repository structure

```
README.md  requirements.txt  PACKAGE_VERSION
src/calmsync_sr/             shared code: dataset handling, QC, preprocessing/resampling, features, statistics
tests/                       72 automated tests on synthetic signals (no dataset or network needed)
configs/                     dataset, pilot, preprocessing and analysis settings; frozen file manifests
docs/experiment_index.md     list of experiments
experiments/                 one folder per experiment
  experiment-01-openeuro-ds004148-feature-analysis/
    README.md  report.md  dataset.md  methodology.md  analysis_plan.md
    feature_definitions.md  qc_report.md  limitations.md  decisions.md
    notebooks/               Google Colab notebooks 01–03 that run the experiment
    results/                 feature_comparison.csv, track_a/, validation/, runs/ (archived run outputs)
    figures/                 final figures
```

## 6. Reproducing Experiment 1

```
pip install -r requirements.txt
python -m pytest -q tests/                              # 72 tests, no data needed
PYTHONPATH=src python -m calmsync_sr.phase4 .           # rebuilds the final tables and figures from the archived run
```

The full pipeline (dataset download and verification, QC, resampling and feature extraction) runs in Google Colab through
the three notebooks in [`experiments/experiment-01-openeuro-ds004148-feature-analysis/notebooks`](experiments/experiment-01-openeuro-ds004148-feature-analysis/notebooks). The dataset itself is not stored in the repository. See the
[Experiment 1 README](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md#reproducing) for the exact steps.

## 7. Future work

Experiment 1 is the first completed investigation. The next experiments will address the remaining planned comparisons,
including score-level and pretrained-model evaluation, subject to the available data, formulas and validated model
implementations. Each new experiment will be added separately under `experiments/` and listed in the
[experiment index](docs/experiment_index.md).

## 8. Experiment 2: native 160 Hz EEG upsampled to 320 Hz

Experiment 2 is a separate feature-level study. Experiment 1 reduced the rate of 500 Hz recordings; Experiment 2 asks the opposite question: how do the original CalmSync EEG features change when native 160 Hz recordings are digitally upsampled to 320 Hz? The 320 Hz signal is an interpolated copy of the 160 Hz recording, not a genuine 320 Hz acquisition, so it adds no information. Experiment 1 is unchanged and the two pipelines are not merged.

| | Experiment 1 (downsampling) | Experiment 2 (upsampling) |
|---|---|---|
| Question | what changes when the rate is reduced | what changes when the rate is doubled by interpolation |
| Dataset | OpenNeuro ds004148, 500 Hz | PhysioNet EEGMMIDB v1.0.0, native 160 Hz |
| Participants / recordings | 10 / 49 retained | 109 / 109 |
| Channels, condition | Fp1 and Fp2, eyes closed and tasks | Fp1 and Fp2, eyes-closed baseline |
| Rates compared | 500 Hz against 242, 128, 100, 80 Hz | 160 Hz against 320 Hz |
| Scope | original CalmSync definitions, one analysis track, no model training | same |

Results: change from the 160 Hz value, original CalmSync definitions, 109 recordings (one per participant, 2,616 paired four-second windows). Values are relative changes (%) copied from feature_metrics_recording_level.csv.

| Feature | 160 Hz | 320 Hz | Change | Recording-level r | Class |
|---|---|---|---|---|---|
| Hjorth complexity | 2.507 | 2.618 | +4.36 % | 0.9996 | stable (close to its limits) |
| Wavelet entropy | 0.775 | 0.583 | -25.69 % | 0.964 | changed |
| Gamma power (30 to 45 Hz) | 49.04 | 49.02 | -0.03 % | 1.0000 | stable |
| Alpha power | 266.08 | 266.03 | -0.02 % | 1.0000 | stable |

Of the 37 catalogue features, 32 are stable, 2 are changed, 0 are degraded and 3 are unavailable. Band powers (delta to gamma) are 0.02 to 0.04 % lower at 320 Hz, a small and very consistent offset. Band ratios, relative powers, spectral entropy, RMS and coherence change by at most 0.02 %. FAA, kurtosis, corrected theta and corrected beta change by less than 0.0003 in their own units (absolute differences, not percentages).

Wavelet entropy decreases by about 26 % because the same four Haar levels now span twice the frequency range, and the finest level (80 to 160 Hz) holds almost no energy after upsampling. Hjorth complexity increases by about 4.4 % in every participant. It is classified stable only narrowly, and it is classified changed in the sensitivity analysis on unflagged windows (+4.2 %, 60 recordings), so it should be treated as rate-dependent.

res_theta, rTR_theta and rTR_alpha cannot be evaluated: EEGMMIDB has no rest recording after the tasks. They are blank in the CSV, not zero.

Scope of the evidence. Experiment 2 compares native 160 Hz recordings with a digitally upsampled copy of themselves. It does not show that upsampling improves quality, it is not equivalent to a genuine 320 Hz acquisition, and it does not validate CalmSync hardware or pretrained models. EEGMMIDB uses a different headset and cohort from CalmSync, and the study is feature-level only (no model-level robustness).

Experiment 2 documentation, all in experiments/experiment-02-physionet-eegmmidb-upsampling-160-320: [README](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/README.md) · [Full report](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/results/reports/final_report.md) · [Feature metrics CSV](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/results/csv/feature_metrics_recording_level.csv) · [All result CSVs](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/results/csv) · [Figures](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/results/figures) · [Recording manifest](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/data_manifest/recordings_manifest.csv) · [Feature definitions](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/docs/feature_definitions.md) · [Configuration](experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/config/experiment.yaml)

Reproducing Experiment 2 (commands run from the experiment folder, with PYTHONPATH=src:../../src): pip install numpy scipy pandas pyyaml pywavelets matplotlib pytest, then python -m upsampling_sr.run extract (downloads about 140 MB of EDF files and verifies SHA-256), python -m upsampling_sr.run analyze (metrics, sensitivity analysis, figures), python -m upsampling_sr.report (rebuilds the final report), and python -m pytest -q in tests (21 tests on synthetic data, no download needed). The raw EDF files are not stored in the repository.

## 9. Experiment 3: LSTM Focus prediction across sampling rates

**Objective.** Test whether an LSTM trained on raw 160 Hz EEG keeps its CalmSync Focus predictions when the same windows are supplied at 100, 80 and 320 Hz.

**Data and input.** PhysioNet EEGMMIDB (native 160 Hz). The models receive raw Fp1 and Fp2 only; the Focus target is derived from eight engineered features and computed once from the native 160 Hz signal.

**Models.** Two LSTMs are trained independently at 160 Hz only, with the same procedure and data split:

- **LSTM 1:** 2 layers, 64 hidden units (larger, deeper)
- **LSTM 2:** 1 layer, 32 hidden units (smaller, simpler)

Each model is then evaluated, without retraining, at 160, 100, 80 and 320 Hz.

**Main finding.** LSTM 2 shows smaller prediction changes across sampling rates than LSTM 1. However, predictive performance is limited and only nine participants were tested, so the results do not allow a definitive conclusion about sampling-rate robustness.

Details: [Experiment 3 report](experiments/experiment-03-focus-lstm-cross-rate/results/report.md) and [Experiment 3 README](experiments/experiment-03-focus-lstm-cross-rate/README.md).


## 10. Experiment 4: calibrated Focus prediction with published EEG models

The band is worn by seated people and starts with a short resting calibration. Experiment 4 gives every model that calibration (the wearer's own resting EEG) and compares EEGNet, ShallowFBCSPNet and Deep4Net (validation only, as it cannot process 100/80 Hz windows) with the Experiment 3 LSTMs. The data, labels and 45 / 10 / 9 participant split are the same as in Experiment 3. Models are chosen on validation participants only, then run unchanged at 160, 100, 80 and 320 Hz.

| Model (test MAE, Focus points) | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| LSTM 1 (selected on validation) | 12.0 | 15.0 | 16.9 | 16.9 |
| ShallowFBCSPNet | 11.3 | 14.5 | 16.3 | 18.0 |
| EEGNet | 13.2 | 14.4 | 16.0 | 19.1 |
| LSTM 2 | 13.4 | 15.9 | 17.6 | 18.1 |

A constant guess scores 24.2 and the uncalibrated Experiment 3 LSTM about 21.5, so calibration roughly halves the error. No published network clearly beat the calibrated LSTM on validation. Accuracy drops by about 3–7 points when the 160 Hz model receives other sampling rates. Only 9 test participants and a formula-derived Focus score, so treat the numbers as indicative.

Details: [Experiment 4 report](experiments/experiment-04-focus-eeg-architectures/results/report.md) and [Experiment 4 README](experiments/experiment-04-focus-eeg-architectures/README.md).

## 11. Experiment 5: features instead of raw EEG, and how low can the 160 Hz error go?

The models read features (a log power spectrum in fixed Hz bins, or band powers and entropies) plus the person's own resting recording, instead of raw EEG samples. Training is at 160 Hz only. Other rates are used only to see which information is lost.

**Part A, rate robustness** (test MAE in Focus points, 9 participants, trained at 160 Hz):

| Model | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| Spectrum input | 13.92 | 13.92 | 13.92 | 13.92 |
| ShallowFBCSPNet (Experiment 4) | 11.28 | 14.53 | 16.27 | 18.01 |
| EEGNet (Experiment 4) | 13.19 | 14.45 | 16.03 | 19.11 |

The spectrum model is unaffected by the sampling rate. Six of the eight Focus features barely change with the rate, but wavelet entropy changes by 16 to 28 %, which alone shifts Focus by 4 to 6 points. So part of Experiment 4's drop comes from the formula, not the models. The resampling method hardly matters.

**Part B, lower error at 160 Hz** (18 input variants, validation MAE averaged over 3 seeds): features cut validation MAE from about 14 (raw EEG) to about 9 to 10. Calibration is the most important information (removing it raises MAE from 9.2 to 21.7). PCA with 12 components loses what matters, while PLS keeps it with 8 inputs. On the 9 test participants the validation-selected spectrum model did not beat Experiment 4 (13.9 against 11.3 to 13.4), but band powers plus entropies scored 9.9. That variant was not chosen by validation, so Part C re-checked it with 5-fold cross-validation over 55 participants. The lead was not confirmed (10.90 against 10.27 for the spectrum). The best variant was band powers, entropies and extra features scaled by the person's own resting median and spread (cross-validated MAE 9.23, test MAE 8.16 after averaging 3 seeds). Shortening the resting recording to 15 windows costs about 1.7 points and to 8 windows about 3.

The spectrum contains what the Focus formula uses, and giving the formula's own features gives near-zero error, so the results show what information matters, not independent evidence about focus. Details, tables and interpretation: [Experiment 5 README](experiments/experiment-05-focus-spectrum-features/README.md).

## 12. Two-stage MLP with augmented training windows

An MLP reads the Welch spectrum of a 4 s window (log power and compressed linear power at each 1 Hz bin, 1 to 45 Hz, two channels) and predicts the eight Focus features. The CalmSync formula, baseline step and weights are used unchanged to turn them into Focus. Training windows are augmented (blends, channel swap, sign flip, time reversal, amplitude scaling) and the extra windows are labelled with the exact feature calculation. Training is at 160 Hz only.

Test MAE in Focus points (9 participants, mean of 3 seeds, resampled to the rate and back to 160 Hz for the other rates):

| Model | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| MLP, 10,000 steps | 4.38 | 4.39 | 7.51 | 4.38 |
| MLP, weighted loss, 16,000 steps | 4.21 | 4.21 | 6.57 | 4.21 |

The earlier two-stage model without augmentation scored about 7.4 to 7.8 at 160 Hz. The table uses 60 windows per test participant, so its 160 Hz values differ slightly from the full test MAE (4.34 and 4.44). Seeds differ by up to 2.3 points. The error is unchanged down to 100 Hz and rises at 80 Hz. The training labels come from the formula itself, a run without augmentation has not been done, and the table does not show how the features behave when computed natively at a lower rate. Details, tables and limitations: [MLP experiment README](experiments/experiment-mlp-focus-augmented/README.md).
