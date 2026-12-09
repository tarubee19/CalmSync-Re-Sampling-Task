# CalmSync Re-Sampling Task

## Project Overview

This project investigates and develops methods for making EEG models robust to changes in sampling frequency, so
that a model produces comparable results when it receives EEG signals sampled at different frequencies while the input
duration stays the same. The work is ongoing; one experiment has been completed so far.

## Experiment 1: OpenNeuro ds004148 Feature Analysis

A feature-level investigation of how reducing the sampling frequency affects the individual EEG features defined by
CalmSync, using a public EEG dataset. **Pretrained model performance has not yet been evaluated.**

## Dataset

[OpenNeuro ds004148](https://openneuro.org/datasets/ds004148) v1.0.1 (CC0): 60 participants, 3 sessions and 5
conditions (eyes open and eyes closed at rest, mental arithmetic, memory, music), 61 channels at an original sampling
rate of 500 Hz. The analysis uses the frontal channels Fp1 and Fp2 and a pilot of ten participants.

## Methodology

The 500 Hz recordings were digitally resampled to 242, 128, 100 and 80 Hz after identical filtering. Each individual
CalmSync feature was computed on four-second windows with two-second steps at every rate and compared with its 500 Hz
value. Two analyses are kept separate: **Track A** uses the original CalmSync definitions (up to 45 Hz) and **Track B**
restricts all features to a common 0.5–30 Hz range.

## Key Findings

* Most individual features remained stable at every sampling rate.
* Hjorth complexity showed a systematic, sampling-rate-dependent change.
* The original wavelet entropy definition was sensitive to the sampling rate.
* Some high-frequency features became unavailable at 80 Hz because of the Nyquist limit.

Details: [full report](experiments/experiment-01-openeuro-ds004148-feature-analysis/report.md) and
[feature comparison table](experiments/experiment-01-openeuro-ds004148-feature-analysis/results/feature_comparison.csv).

## Repository Structure

```
README.md
docs/experiment_index.md
experiments/
  experiment-01-openeuro-ds004148-feature-analysis/
    README.md  report.md  methodology.md  dataset.md
    results/  figures/  notebooks/
src/calmsync_sr/
tests/  configs/  requirements.txt
```

## Reproducibility

See the [Experiment 1 reproduction instructions](experiments/experiment-01-openeuro-ds004148-feature-analysis/README.md#reproducing).

## Future Work

Further experiments, including evaluation of pretrained models at different sampling rates, will be added as the
research progresses; see the [experiment index](docs/experiment_index.md).
