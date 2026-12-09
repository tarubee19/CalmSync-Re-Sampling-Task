# CalmSync EEG Re-Sampling Research

## 1. Project objective

This project investigates and develops methods for making EEG models **robust to changes in sampling frequency**: a
model trained or developed on EEG at one sampling rate should give comparable results when it receives EEG at another
rate, as long as the input duration stays the same. For example, a model trained on 256 Hz EEG with a four-second input
window should ideally behave comparably when given 128 Hz data covering the same four seconds.

This matters because EEG hardware records at different rates, and a lower rate changes what the signal contains: the
highest representable frequency falls, anti-aliasing filters alter the spectrum, and any calculation that uses
high frequencies or sample counts can shift. Without knowing which parts of a pipeline are affected, the same model can
silently give different outputs on different devices.

## 2. Research scope and planned investigation

Only Experiment 1 (Section 3) has been completed. The rest is planned and has not been performed.

| # | Investigation | Status |
|---|---|---|
| 1 | **Raw EEG signal comparison.** Original versus resampled signals: waveform and signal characteristics, preprocessing differences, signal quality and artefacts, frequency spectrum and frequency information loss, and the effects of filtering and anti-aliasing. | Planned |
| 2 | **Individual CalmSync features.** Which features change when the sampling frequency is reduced (below). | **Experiment 1 (completed, pilot)** |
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

**Why a public dataset.** A suitable public dataset makes the analysis verifiable and reproducible by anyone.
**Why ds004148.** It is openly licensed, recorded at a high rate that can be reduced
to every target rate, contains the CalmSync channels in every recording, covers rest and cognitive conditions, and has
three sessions per participant.

| | Full dataset | Used in Experiment 1 (pilot) |
|---|---|---|
| Dataset | OpenNeuro ds004148 v1.0.1, **CC0** | same |
| Participants | 60 | **10** (sub-01 to sub-10) |
| Sessions / conditions | 3 sessions, 5 conditions (eyes open, eyes closed, mental arithmetic, memory, music) | session 1, all 5 conditions |
| Channels / rate | 61 EEG channels, **500 Hz** | **Fp1 and Fp2** only, 500 Hz original |
| Recordings | 900 | **50**, of which **49 retained after QC** |
| Analysed groups | | **40** eyes-closed/task recordings (primary), **9** eyes-open recordings (analysed separately) |

Sessions 2 and 3 of the same ten participants were used only as a day-to-day variability yardstick at 500 Hz.

**What we did.** We took the recordings originally sampled at 500 Hz and digitally resampled them to **242, 128, 100
and 80 Hz** with consistent preprocessing, anti-alias filtering and four-second windows with two-second steps. We
calculated each individual CalmSync feature at every rate and compared it with its original 500 Hz value. This was a
**feature-level investigation, not a pretrained-model evaluation.** Two frequency-range settings were analysed
separately: the original CalmSync definitions (up to 45 Hz) and a common 0.5–30 Hz range that every rate supports;
details are in the report.

## 4. Experiment 1: numerical results

Change from the 500 Hz value, original CalmSync definitions, eyes closed + tasks (40 recordings, 10 participants).
`%` is a relative change; `Δ` is an absolute difference in the feature's own units. Values are copied from
[`feature_comparison.csv`](experiments/experiment-01-openeuro-ds004148-feature-analysis/results/feature_comparison.csv).

| Feature | 242 Hz | 128 Hz | 100 Hz | 80 Hz | Result |
|---|---|---|---|---|---|
| **Hjorth complexity** | −1.90 % | −7.78 % | −12.42 % | −17.79 % | Falls as the rate falls |
| **Wavelet entropy** | +61.31 % | +116.37 % | +134.00 % | +147.04 % | Changes substantially at every rate |
| **Gamma power** | +0.05 % | +0.05 % | −3.11 % (attenuated) | unavailable | Needs 30–45 Hz; 80 Hz limit is 40 Hz |
| Alpha power | +0.04 % | +0.05 % | +0.02 % | +0.03 % | Stable |
| Theta/beta ratio (TBR) | +0.03 % | +0.00 % | −0.01 % | +0.00 % | Stable |
| RMS | +0.01 % | +0.01 % | −0.07 % | −0.56 % | Stable |
| Coherence (alpha) | +0.00 % | +0.00 % | −0.00 % | +0.00 % | Stable |
| FAA | Δ < 0.0001 | Δ < 0.0001 | Δ < 0.0001 | Δ < 0.0001 | Stable (absolute difference) |

Wavelet entropy at 80 Hz is classed as degraded; at the other rates it is changed.

* **Most individual features remained stable.** Band powers (Delta to Beta), band ratios and coherence changed by at
  most 0.07 % at every rate, and RMS by at most 0.56 %. FAA, kurtosis and corrected theta changed by less than 0.005 in
  their own units (absolute differences).
* **Hjorth complexity decreased** with the sampling frequency, because it is built from differences between neighbouring
  samples, whose size depends on the sampling interval.
* **Wavelet entropy changed substantially** because the same Haar wavelet levels represent different frequency
  ranges at different sampling rates.
* **At 80 Hz these are unavailable under their original definitions** because they need frequencies up to 45 Hz and the
  Nyquist limit is 40 Hz: gamma, corrected beta, relative band powers (delta, theta, alpha), MWI, high-beta share and
  spectral entropy.
* **At 100 Hz these features are computable but attenuated** (for example gamma −3.11 %, corrected beta shifted by an
  absolute +0.0226), because the anti-alias filter reduces the 40–45 Hz range.
* **res_theta, rTR_theta and rTR_alpha could not be evaluated** at any rate: the dataset has no rest recording after
  the tasks.

These are digital resampling results on a ten-participant pilot. They do not show that a physical lower-rate device
behaves the same, and **model-level robustness has not been established.**

<p align="center"><img src="experiments/experiment-01-openeuro-ds004148-feature-analysis/figures/fig14_final_feature_changes.png" width="720" alt="Change of every CalmSync feature at 242, 128, 100 and 80 Hz relative to 500 Hz"></p>

**Experiment 1 documentation:**
[Full report](experiments/experiment-01-openeuro-ds004148-feature-analysis/report.md) ·
[Feature comparison CSV](experiments/experiment-01-openeuro-ds004148-feature-analysis/results/feature_comparison.csv) ·
[Dataset](experiments/experiment-01-openeuro-ds004148-feature-analysis/dataset.md) ·
[Methodology](experiments/experiment-01-openeuro-ds004148-feature-analysis/methodology.md) ·
[Experiment README](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md) ·
[Reproducibility](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md#reproducing)

## 5. Repository structure

```
README.md
requirements.txt  PACKAGE_VERSION  .gitignore
src/calmsync_sr/                  shared Python package (data handling, QC, preprocessing, features, analysis)
tests/                            72 tests on synthetic data
configs/                          dataset, pilot, preprocessing and analysis settings; frozen file manifests
data/                             raw data location (git-ignored; see data/README.md)
docs/experiment_index.md          list of experiments
experiments/
  experiment-01-openeuro-ds004148-feature-analysis/
    README.md                     contents and reproduction steps
    report.md                     full research report
    dataset.md  methodology.md  analysis_plan.md  feature_definitions.md  qc_report.md
    limitations.md  decisions.md
    results/                      feature_comparison.csv, track_a/, track_b/, validation/,
                                  availability_reliability_summary.csv, runs/, dataset_preview_2026-12-08/
    figures/                      final figures
    notebooks/                    Google Colab notebooks 01–03
```

## 6. Future work

Experiment 1 is the first completed investigation. The next experiments will address the remaining planned comparisons,
including score-level and pretrained-model evaluation, subject to the available data, formulas and validated model
implementations. Each new experiment will be added separately under `experiments/` and listed in the
[experiment index](docs/experiment_index.md).
