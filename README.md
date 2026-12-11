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

The research roadmap has four stages. **Only Experiment 1 (Section 3), which covers stage 2, has been completed.** The other stages are planned and have not been performed.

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

## 8. Experiment 2: upsampling from native 160 Hz to interpolated 320 Hz

Experiment 2 is a separate feature-level study. Experiment 1 reduced the rate of 500 Hz recordings; Experiment 2 asks the opposite question: how do the original CalmSync features change when native 160 Hz EEG is digitally upsampled to 320 Hz? It uses PhysioNet EEGMMIDB eyes-closed baseline recordings of 109 participants, Fp1 and Fp2 only, one analysis track and the original CalmSync definitions and frequency ranges. The 320 Hz signal is an interpolated copy of the 160 Hz recording, not a genuine 320 Hz acquisition, and the study does not validate CalmSync hardware or models. 32 of 34 computable features are classified stable; wavelet entropy (about -26 %) changed and Hjorth complexity (about +4 %) is borderline. Folder: experiments/experiment-02-physionet-eegmmidb-upsampling-160-320, with its own README, report, results, tests and reproduction steps. Experiment 1 files are unchanged.
