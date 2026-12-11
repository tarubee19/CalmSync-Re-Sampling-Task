# Original CalmSync features at 160 Hz versus digitally upsampled 320 Hz

## A. Objective

Research question: **How do the original CalmSync EEG features change when native 160 Hz EEG recordings are digitally upsampled to 320 Hz?**

This is a feature-level study. No model is trained or evaluated, and nothing here says how a CalmSync model would behave. There is one analysis track: the original CalmSync feature definitions and frequency ranges (including gamma 30 to 45 Hz), unchanged. The 160 Hz recording is the reference; the 320 Hz signal is a polyphase-interpolated copy of it. It is **not** a 320 Hz acquisition and contains no information above 80 Hz.

## B. Dataset

- Source: PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) v1.0.0, 109 participants, 64 channels, EDF, 160 Hz (https://physionet.org/content/eegmmidb/1.0.0/).
- Recording used: run R02 (baseline, eyes closed, about 60 s) of every participant. R01 and the task runs were not downloaded.
- Verified from the EDF headers before processing (all 109 files): sampling rate 160.0 Hz, 65 signals (64 EEG plus annotations), physical unit µV, duration 61 s (108 files) or 60 s (1 file). Channel labels carry a trailing dot ("Fp1.", "Fp2."); the dot is stripped for matching only, and each recording's matched labels are logged in the manifest. Fp1 and Fp2 were present, unambiguous and finite in every recording, so no electrode was substituted.
- Integrity: every file matched the SHA-256 published by PhysioNet (109 of 109).
- Inclusion: 109 of 109 participants, 2616 paired windows (24 per recording). No participant or recording was excluded; the manifest (`data_manifest/recordings_manifest.csv`) lists status and reason for each.
- Mains: the 50 Hz line ratio is about 1 in all recordings (median 1.01), while the 60 Hz ratio is far above 1 in 40 recordings (median 4.0), so US 60 Hz mains is the relevant interference.
- Differences from CalmSync data: a different headset and electrode hardware, a different reference, a different population and a different recording context. Only Fp1 and Fp2 are used, as in CalmSync.

## C. Methodology

**Preprocessing (identical for both conditions, applied once at 160 Hz before upsampling).** 60 Hz notch (IIR, Q = 30, zero-phase `filtfilt`); 0.5 Hz high-pass and 45 Hz low-pass, both Butterworth order 4, zero-phase `sosfiltfilt` (effective order 8, no phase delay, scipy odd-extension edge padding). The 50 Hz notch of Experiment 1 was replaced by 60 Hz for this dataset; the other filters follow Experiment 1.

**Upsampling.** `scipy.signal.resample_poly(up=2, down=1)` with an explicit linear-phase Kaiser FIR (75 taps, designed at 320 Hz): flat to 64 Hz (0.8 of the original Nyquist), at least 60 dB down from 80 Hz upward, passband ripple within ±0.004 dB. This removes the spectral image above 80 Hz; the polyphase method keeps every original sample at an even index (tested). The reference signal is never modified.

**Windows.** 4 s windows, 2 s step, first and last 5 s skipped, identical start times in seconds (640 samples at 160 Hz, 1280 at 320 Hz), then a 3rd-order polynomial detrend per window and channel (as in Experiment 1).

**Features.** The validated Experiment 1 implementation is reused unchanged (`calmsync_sr.features`): band powers, ratios, corrected θ and β, relative powers, FAA, spectral entropy, Haar 4-level wavelet entropy, RMS, kurtosis, Hjorth complexity, Fp1 to Fp2 coherence. Welch with 1 s Hann segments gives the same 1 Hz grid at both rates; all bands are in physical Hz and every band, including gamma up to 45 Hz, is below both Nyquist frequencies (80 and 160 Hz). Hjorth complexity is a ratio of mobilities, so the sampling interval cancels; the first and second differences are taken per sample at both rates. Session-level features (res_theta, rTR_theta, rTR_alpha) need a post-task rest and are marked unavailable, never zero.

**Haar levels are not rate-invariant.** The original wavelet entropy uses 4 Haar levels whatever the sampling rate, so the physical frequency range of each coefficient set doubles at 320 Hz:

| coefficient set | 160 Hz range (Hz) | 320 Hz range (Hz) | energy share 160 Hz | energy share 320 Hz |
|---|---|---|---|---|
| A4 | 0 to 5 | 0 to 10 | 0.494 | 0.670 |
| D4 | 5 to 10 | 10 to 20 | 0.177 | 0.163 |
| D3 | 10 to 20 | 20 to 40 | 0.166 | 0.109 |
| D2 | 20 to 40 | 40 to 80 | 0.114 | 0.045 |
| D1 | 40 to 80 | 80 to 160 | 0.048 | 0.013 |

Nothing was adjusted to hide this.

**Metrics.** Window level (descriptive only, because windows within a recording overlap): MAE, MAPE, mean and median % change, Pearson, Spearman, Bland-Altman. Recording level (the inferential unit: one recording per participant, windows averaged): the same, plus the within-recording window correlation and participant-clustered bootstrap intervals (n = 1000, seed 20261211). Percentages and MAPE are given only for strictly positive, ratio-scale features; for FAA, kurtosis, θc and βc only absolute differences are reported. The Experiment 1 classification is reused with its thresholds unchanged: *stable* if r and rho across recordings are at least 0.95, the median within-recording r at least 0.90, the standardised bias below 0.20 and the relative bias below 0.05; *degraded* if r or rho is below 0.90 or the window r below 0.75; otherwise *changed*.

**Window QC.** Amplitude, flatness and repeated-sample flags from Experiment 1 are computed on the 160 Hz window and carried to its 320 Hz partner. On this dataset the 200 µV range flag fires on typical frontal recordings (the pilot median 4 s range of participants 1 to 10 was 90 to 310 µV), so it is an annotation, not an exclusion: 26 recordings had no flagged window, 33 had all windows flagged, and 1390 of 2616 windows were flagged overall. The primary analysis keeps every window; a sensitivity analysis uses unflagged windows only (60 recordings with at least 8 unflagged windows).

## D. Results

Of the 37 catalogue features, 32 are classified *stable*, 2 *changed*, 0 *degraded* and 3 *unavailable*.

**Spectral, amplitude, entropy and coherence features are essentially unchanged.** Across the 31 stable features other than Hjorth complexity, recording-level correlations are at least 1.00000 (Pearson) and 0.99997 (Spearman), and the median within-recording window correlation is at least 0.99998. Absolute band powers are lower at 320 Hz by 0.024 to 0.038 % on average (a small, systematic and very consistent offset); ratios, relative powers, spectral entropy, coherence and RMS change by less than 0.02 % in the mean.

**Hjorth complexity increases by about 4.4 %** (mean 2.507 to 2.618; MAE 0.111; r = 0.9996). Ranking and linear agreement are almost perfect, but the shift grows with complexity (see fig. 7) and is positive in every participant. It is classified *stable* by the pre-registered rule, close to its limits (standardised bias 0.165 against 0.20, relative bias 0.044 against 0.05). In the unflagged-window sensitivity analysis it crosses the line to *changed* (standardised bias 0.232). It should be treated as rate-dependent. A plausible cause is that first and second differences of an oversampled, band-limited signal approximate its derivatives differently from those of the 160 Hz samples; this was not isolated separately.

**Wavelet entropy decreases by about 26 %** (mean 0.775 to 0.583; MAE 0.191; r = 0.964, rho = 0.971), classified *changed* (systematic bias; the correlations are also close to 0.95). The cause is structural: the same 4 Haar levels now span twice the frequency range, and the finest level (80 to 160 Hz) holds almost no energy after upsampling (0.013 of window energy, against 0.048 for D1 at 160 Hz; the Haar filter is not ideal, so it is not exactly zero), so energy concentrates in the approximation and coarser sets and the entropy falls. With the unflagged windows only the picture is the same (-23.4 % change, r = 0.953).

### Feature-wise results (recording level, n = 109)

| feature | mean 160 | mean 320 | MAE | mean % change | r (rec.) | rho (rec.) | median r (windows) | BA bias | LoA low | LoA high | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| delta | 685.7 | 685.5 | 0.1732 | -0.02496 | 1 | 1 | 1 | -0.0002496 | -0.0005123 | 1.3e-05 | stable |
| theta | 203.3 | 203.2 | 0.07174 | -0.03573 | 1 | 1 | 1 | -0.0003574 | -0.0004852 | -0.0002295 | stable |
| alpha | 266.1 | 266 | 0.05633 | -0.02363 | 1 | 1 | 1 | -0.0002363 | -0.0003671 | -0.0001054 | stable |
| beta | 156.3 | 156.3 | 0.05072 | -0.03226 | 1 | 1 | 1 | -0.0003226 | -0.00036 | -0.0002853 | stable |
| low_beta | 85.07 | 85.05 | 0.02299 | -0.02745 | 1 | 1 | 1 | -0.0002746 | -0.0003215 | -0.0002276 | stable |
| high_beta | 71.23 | 71.21 | 0.02773 | -0.03847 | 1 | 1 | 1 | -0.0003848 | -0.000434 | -0.0003356 | stable |
| gamma | 49.04 | 49.02 | 0.01405 | -0.02846 | 1 | 1 | 1 | -0.0002847 | -0.0003077 | -0.0002617 | stable |
| rel_delta | 0.4074 | 0.4075 | 2.112e-05 | 0.001271 | 1 | 1 | 1 | 1.271e-05 | -0.0001424 | 0.0001678 | stable |
| rel_theta | 0.1634 | 0.1634 | 1.199e-05 | -0.007888 | 1 | 1 | 1 | -7.889e-05 | -0.0002125 | 5.475e-05 | stable |
| rel_alpha_avg | 0.2245 | 0.2245 | 1.313e-05 | 0.003227 | 1 | 1 | 1 | 3.227e-05 | -9.839e-05 | 0.0001629 | stable |
| EI | 0.4978 | 0.4978 | 1.951e-05 | -0.002204 | 1 | 1 | 1 | -2.204e-05 | -0.0001405 | 9.64e-05 | stable |
| TBR | 1.476 | 1.476 | 9.36e-05 | -0.003439 | 1 | 1 | 1 | -3.439e-05 | -0.000162 | 9.32e-05 | stable |
| arousal | 1.174 | 1.174 | 5.642e-05 | 0.002872 | 1 | 1 | 1 | 2.871e-05 | -8.036e-05 | 0.0001378 | stable |
| MWI | 1.078 | 1.078 | 0.0001477 | -0.01205 | 1 | 1 | 1 | -0.0001205 | -0.0002245 | -1.658e-05 | stable |
| fatigue | 3.369 | 3.369 | 0.0002412 | 0.002762 | 1 | 1 | 1 | 2.761e-05 | -0.0001045 | 0.0001597 | stable |
| alpha_share | 0.3858 | 0.3859 | 2.104e-05 | 0.005821 | 1 | 1 | 1 | 5.821e-05 | -3.962e-06 | 0.0001204 | stable |
| theta_alpha | 1.088 | 1.088 | 0.0001513 | -0.01218 | 1 | 1 | 1 | -0.0001218 | -0.0002275 | -1.614e-05 | stable |
| low_high_beta | 1.391 | 1.391 | 0.0001596 | 0.01112 | 1 | 1 | 1 | 0.0001112 | 3.886e-05 | 0.0001835 | stable |
| high_beta_share | 0.07169 | 0.07169 | 7.13e-06 | -0.01085 | 1 | 1 | 1 | -0.0001086 | -0.0002288 | 1.167e-05 | stable |
| stress_index | 1.043 | 1.043 | 6.349e-05 | -0.00755 | 1 | 1 | 1 | -7.55e-05 | -0.0001933 | 4.229e-05 | stable |
| FAA | 0.009573 | 0.009576 | 8.37e-06 | n/a | 1 | 1 | 1 | 3.09e-06 | -2.035e-05 | 2.653e-05 | stable |
| spectral_entropy_fp1 | 0.7076 | 0.7076 | 2.711e-05 | -0.003472 | 1 | 1 | 1 | -2.308e-05 | -7.628e-05 | 3.013e-05 | stable |
| spectral_entropy_avg | 0.7021 | 0.7021 | 2.764e-05 | -0.003694 | 1 | 1 | 1 | -2.441e-05 | -7.434e-05 | 2.551e-05 | stable |
| wavelet_entropy_fp1 | 0.7801 | 0.5885 | 0.1916 | -25.54 | 0.963 | 0.9656 | 0.9561 | -0.1916 | -0.2671 | -0.1161 | changed |
| wavelet_entropy_avg | 0.7746 | 0.5832 | 0.1915 | -25.69 | 0.9639 | 0.9707 | 0.9591 | -0.1915 | -0.2656 | -0.1173 | changed |
| rms_avg | 36.45 | 36.45 | 0.004066 | -0.01022 | 1 | 1 | 1 | -0.0001022 | -0.0002711 | 6.678e-05 | stable |
| kurtosis_avg | 0.4224 | 0.4224 | 0.0008153 | n/a | 1 | 1 | 1 | -3.554e-05 | -0.002852 | 0.002781 | stable |
| kurtosis_fp1 | 0.4101 | 0.4102 | 0.0008361 | n/a | 1 | 1 | 1 | 0.0001299 | -0.002177 | 0.002437 | stable |
| hjorth_complexity_avg | 2.507 | 2.618 | 0.1108 | 4.355 | 0.9996 | 0.9993 | 0.9997 | 0.0426 | 0.02719 | 0.05801 | stable |
| coh_theta | 0.7915 | 0.7915 | 1.197e-06 | 0.0001258 | 1 | 1 | 1 | 9.025e-07 | -1.596e-06 | 3.401e-06 | stable |
| coh_alpha | 0.8374 | 0.8374 | 1.011e-06 | 9.345e-05 | 1 | 1 | 1 | 7.454e-07 | -1.522e-06 | 3.013e-06 | stable |
| coh_beta | 0.6799 | 0.6799 | 5.436e-07 | -2.741e-05 | 1 | 1 | 1 | -1.216e-07 | -1.457e-06 | 1.214e-06 | stable |
| theta_c | 1.397 | 1.397 | 0.0002026 | n/a | 1 | 1 | 1 | -0.0001981 | -0.0004042 | 8.108e-06 | stable |
| beta_c | 2.031 | 2.031 | 0.0001072 | n/a | 1 | 1 | 1 | -0.0001072 | -0.0001449 | -6.941e-05 | stable |
| res_theta | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | unavailable |
| rTR_theta | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | unavailable |
| rTR_alpha | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | unavailable |

BA values are on the natural-log scale for log-scale features (see config) and on the raw scale otherwise. Full tables with bootstrap intervals: `results/csv/feature_metrics_recording_level.csv`, window level: `results/csv/feature_metrics_window_level.csv`, unflagged-window sensitivity: `results/csv/sensitivity_unflagged_*.csv`.

### Figures

1. `fig01_values_160_vs_320.png`: 160 Hz against 320 Hz recording means for the key features.
2. `fig02_percent_change.png`: mean and median % change.
3. `fig03_mae.png`: mean absolute error.
4. `fig04_correlation.png`: Pearson, Spearman and within-recording window correlation.
5. `fig05_bland_altman.png`: Bland-Altman plots for six key features.
6. `fig06_participant_variation.png`: per-participant % change.
7. `fig07_hjorth_wavelet_detail.png`: Hjorth complexity and wavelet entropy in detail.
8. `fig08_haar_levels.png`: Haar coefficient sets, nominal Hz ranges and measured energy shares (supports section C).

## E. Interpretation

For the original CalmSync spectral definitions, interpolating 160 Hz data to 320 Hz changes almost nothing: the information below 80 Hz is the same, the Welch grid is the same, and all CalmSync bands lie well below the original Nyquist frequency. The residual differences (about 0.02 to 0.04 % in absolute powers) are of the size expected from a finite-length interpolation filter and finite-precision processing, and are far smaller than between-participant differences.

Two features respond to the sampling rate by construction, not because information was gained or lost. Wavelet entropy depends on how many Haar levels cover which frequencies, and Hjorth complexity depends on the spacing of the samples used for its differences. For these two, values computed at different sampling rates should not be compared or pooled, whether the higher rate is native or interpolated.

## F. Limitations

- Interpolation does not recover information: the 320 Hz signal has no content above 80 Hz and is not a genuine 320 Hz recording. Agreement of the spectral features is therefore expected, and says nothing about hardware sampled at 320 Hz.
- EEGMMIDB uses different headset, electrodes, reference and population from CalmSync; the results show the behaviour of the feature definitions, not of CalmSync hardware or models.
- One eyes-closed baseline per participant (109 recordings, 24 overlapping windows each); window-level statistics are descriptive, and the recording-level results are the inferential ones.
- Session-level features are unavailable because there is no post-task rest.
- The amplitude QC flag marks about half of the windows on this dataset. It was not used for exclusion; the sensitivity analysis on unflagged windows (60 recordings) gives the same picture, with Hjorth complexity moving to *changed*.
- The 60 Hz notch replaces Experiment 1's 50 Hz notch because the mains frequency differs; the other filters are inherited.
- Recording-level features here are rounded to 6 significant digits in the transferred window table (Colab run); recomputing from it reproduces the Colab recording-level metrics to within 3e-5.

## G. Conclusion

With the original CalmSync definitions and frequency ranges, 32 of the 34 computable features are classified stable when 160 Hz recordings are upsampled to 320 Hz. 31 of them are stable by a wide margin: all band powers, ratios, relative powers, FAA, spectral entropy, RMS, kurtosis, coherence, θc and βc. Hjorth complexity (+4.4 %) passes the rule only narrowly and fails it in the sensitivity analysis, and wavelet entropy (-26 %) is classified changed; both depend on the sampling rate by definition. This study does not show that upsampling improves signal quality, nor that it validates CalmSync hardware or models.
