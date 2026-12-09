# How CalmSync's individual EEG features change when the sampling rate is reduced from 500 Hz

**Final research report: CalmSync EEG sampling-rate robustness**
Basil Health AI · 9 December 2026 · evidence: multi-rate run `20261209T064627Z`

> **Experiment 1 of the broader project on EEG model robustness to sampling-rate changes.**
> **What this report covers.** The individual EEG features (building blocks) defined in the CalmSync
> formula reference, and nothing else. No pretrained model, model prediction or CalmSync score was tested.
> Lower sampling rates were created by **digitally resampling recordings that were acquired at 500 Hz**.

## 1. Objective

EEG models and feature pipelines are usually developed with data recorded at one sampling frequency. If the
frequency changes, the same brain signal is described by fewer samples per second, the highest frequency that
can be represented (half the sampling rate, the Nyquist limit) falls, and any calculation that uses sample
counts or high frequencies can change. The broader research objective is to investigate and develop methods for making EEG models robust to changes in
sampling frequency, so that a model produces comparable results on EEG sampled at different frequencies while
the input duration stays the same.

This study answers one part of that question. We did **not** test a pretrained model. We took the individual
features defined in the CalmSync formula reference and asked, for each one, what happens when 500 Hz EEG is
reduced to 242 Hz (the CalmSync device rate), 128, 100 and 80 Hz:

* Does it stay the same (**stable**)?
* Does it change systematically (**changed**) or stop tracking the 500 Hz values (**degraded**)?
* Does it become impossible to calculate as defined (**unavailable**)?

## 2. Dataset selection

**Why ds004148.** OpenNeuro ds004148 v1.0.1 ("A test-retest resting and cognitive state EEG dataset", Wang et
al. 2022) was chosen because it is openly licensed (**CC0**), recorded at a high rate (**500 Hz**) that can be
reduced to every target rate, contains Fp1 and Fp2 in all 900 recordings, covers both rest and cognitive
conditions, and has three sessions per participant, which gives a measure of ordinary day-to-day variation.
DEAP was rejected because its licence is academic-only; other candidate datasets ranked lower (`decisions.md`, D1).

**The full dataset.** 60 participants (aged 18–28), 3 sessions (the second 90 minutes after the first, the
third a month later) and 5 conditions: eyes open and eyes closed at rest, then mental arithmetic, memory and
music, the last three with eyes closed. Each recording lasts approximately 300 seconds and has 61 channels
(gel electrodes, FCz reference).

**Why Fp1 and Fp2.** They are the two frontal channels recorded by the CalmSync headset, so only these channels were used.

**What we actually analysed (a pilot, not the full dataset).**

| | Recordings | Participants |
|---|---|---|
| Pilot: sub-01 to sub-10, session 1, five conditions | 50 | 10 |
| Excluded by QC (sub-04 eyes open: 53 % of windows above 200 µV peak to peak) | −1 | |
| **Analysed** | **49** | 10 |
| of which **primary group**: eyes closed + three tasks | **40** | 10 |
| of which eyes open, analysed **separately** (its data show signs of earlier ICA cleaning) | 9 | 9 |
| Day-to-day yardstick: sessions 2 and 3 of the same 10 participants, at 500 Hz only | 100 | 10 |

The other 50 participants were not used. All pilot and test–retest files were checked against OpenNeuro's published checksums.

**Limitations and differences from the CalmSync headset.**

* Lab gel electrodes on a 61-channel cap with an FCz reference, against two dry forehead electrodes with an
  undocumented reference. Absolute amplitudes, FAA and coherence are not expected to match the device.
* The shared files already carry a 50 Hz notch filter, and the acquisition filters are unknown.
* Young, single-site sample; tasks done with eyes closed; fixed condition order.
* The dataset has no rest recording after the tasks.

## 3. Experimental methodology

**Rates.** The original rate is 500 Hz. Comparison rates are 242 (CalmSync device), 128, 100 and 80 Hz.

**Same signal, same filters.** Each 500 Hz recording was filtered once with CalmSync's filters (50 Hz notch,
0.5 Hz high-pass, 45 Hz low-pass) and then resampled to each rate with one anti-aliasing filter design. This
filter passes the signal unchanged up to 80 % of the new Nyquist frequency and removes at least 60 dB from
the Nyquist frequency upward. As a result, resampling is the only thing that differs between rates, but it
also means we did not simulate the filters of a real device.

**Windows.** 4-second windows every 2 seconds (144 per recording, starting at 5 s), at exactly the same time
points for every rate. A slow trend is removed from each window.

**Features.** Power spectra use the Welch method with 1-second segments (1 Hz bins at every rate); band powers
are integrated from them. Ratios, FAA, entropies, RMS, kurtosis, Hjorth complexity, coherence and corrected
theta and beta follow the CalmSync formula reference (`feature_definitions.md`).

**Comparison with 500 Hz.** Each recording gives one mean value per rate. For each feature we report the
change from the 500 Hz value as follows:

* **Percent** (relative change) for ratio-scale features. These are compared on a log scale, so the number is
  the geometric-mean ratio and is marked `%`.
* **Absolute difference** (`Δ`) in the feature's own units for FAA, corrected theta, corrected beta and
  kurtosis, which can be zero or negative. These are never expressed as percentages.
* We also checked correlation (Pearson, Spearman), Bland–Altman limits, window-by-window tracking and a
  participant-clustered bootstrap. The criteria were fixed before the results were seen
  (`analysis_plan.md`): **stable** means correlation ≥ 0.95, window tracking ≥ 0.90 and a bias below
  0.2 between-recording standard deviations (and below 5 % for ratios); **degraded** means correlation below 0.90
  or window tracking below 0.75; **changed** is in between; **unavailable** is decided by rule, and no value is
  computed or filled in.

**Two tracks, never combined.**

* **Track A** uses the CalmSync definitions as written (frequencies up to 45 Hz).
* **Track B** restricts all calculations to 0.5–30 Hz, which every rate carries. Gamma and corrected beta do not
  exist there, the relative powers, MWI, high-beta share and spectral entropy use a 0.5–30 Hz total, and
  wavelet entropy is replaced by an entropy over four fixed frequency bands (0.5–4, 4–8, 8–16, 16–30 Hz).

## 4. Results

### Track A: CalmSync definitions (eyes closed + tasks, 40 recordings, 10 participants)

Change from the 500 Hz value. `%` = relative change; `Δ` = absolute difference in the feature's unit
(`Δ +0.0000` means below 0.00005). † = computable, but the 40–45 Hz range is attenuated by the 100 Hz anti-alias
filter. **Unavailable** means the value cannot be calculated; it is not zero. Fp1-only versions of kurtosis,
spectral entropy and wavelet entropy are in the CSV (Fp1 wavelet entropy at 80 Hz is *changed* rather than *degraded*).

| Feature | What it measures | 500 Hz median | 242 Hz | 128 Hz | 100 Hz | 80 Hz | Interpretation |
|---|---|---|---|---|---|---|---|
| δ power | Power in the 0.5–4 Hz (delta) band, mean of Fp1 and Fp2. | 39.5 µV² | +0.02 % | +0.04 % | +0.02 % | +0.04 % | **Stable** |
| θ power | Power in the 4–8 Hz (theta) band. | 12.8 µV² | +0.07 % | +0.04 % | +0.01 % | +0.03 % | **Stable** |
| α power | Power in the 8–13 Hz (alpha) band. | 7.8 µV² | +0.04 % | +0.05 % | +0.02 % | +0.03 % | **Stable** |
| β power | Power in the 13–30 Hz (beta) band. | 6.09 µV² | +0.04 % | +0.03 % | +0.02 % | +0.03 % | **Stable** |
| Low β power | Power in the 13–20 Hz (low beta) band. | 3.11 µV² | +0.04 % | +0.04 % | +0.02 % | +0.03 % | **Stable** |
| High β power | Power in the 20–30 Hz (high beta) band. | 3.23 µV² | +0.04 % | +0.03 % | +0.02 % | +0.03 % | **Stable** |
| γ power | Power in the 30–45 Hz (gamma) band. | 2.05 µV² | +0.05 % | +0.05 % | −3.11 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| rel_delta | Delta power as a share of total 0.5–45 Hz power. | 0.526 | −0.02 % | +0.00 % | +0.10 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| rel_theta | Theta power as a share of total 0.5–45 Hz power. | 0.192 | +0.03 % | −0.01 % | +0.10 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| rel_alpha | Alpha power as a share of total power (sum of all six bands). | 0.112 | +0.01 % | +0.01 % | +0.11 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| EI | Engagement index, beta / (alpha + theta). | 0.361 | −0.02 % | −0.01 % | +0.01 % | −0.00 % | **Stable** |
| TBR | Theta/beta ratio. | 1.95 | +0.03 % | +0.00 % | −0.01 % | +0.00 % | **Stable** |
| arousal | Beta / theta (the inverse of TBR). | 0.618 | −0.03 % | −0.00 % | +0.01 % | −0.00 % | **Stable** |
| MWI | Mind-wandering index, relative theta / relative alpha. | 2.04 | +0.03 % | −0.02 % | −0.01 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| Fatigue ratio | Fatigue ratio, (theta + alpha) / beta. | 3.14 | +0.02 % | +0.01 % | −0.01 % | +0.00 % | **Stable** |
| Alpha share | Alpha as a share of theta + alpha + beta. | 0.255 | −0.01 % | +0.01 % | +0.00 % | +0.00 % | **Stable** |
| Theta/alpha | Theta / alpha ratio. | 2.04 | +0.03 % | −0.02 % | −0.01 % | +0.00 % | **Stable** |
| Low/high beta | Low beta / high beta ratio. | 1.07 | −0.00 % | +0.01 % | +0.01 % | +0.00 % | **Stable** |
| High-beta share | High beta as a share of total 0.5–45 Hz power. | 0.0586 | +0.00 % | −0.01 % | +0.12 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| Stress index | Beta / alpha ratio. | 1.09 | −0.01 % | −0.02 % | +0.00 % | −0.00 % | **Stable** |
| FAA | Frontal alpha asymmetry, ln alpha(Fp2) − ln alpha(Fp1). | 0.0379 | Δ +0.0000 | Δ −0.0000 | Δ +0.0000 | Δ −0.0000 | **Stable** |
| Spectral entropy | How evenly power is spread across frequencies (0–1). | 0.664 | +0.01 % | +0.00 % | −0.21 % † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| Wavelet entropy | How evenly energy is spread across four Haar wavelet levels (0–1). | 0.35 | +61.31 % | +116.37 % | +134.00 % | +147.04 % | **Changed** at 242–100 Hz; **degraded** at 80 Hz |
| RMS | Root-mean-square signal amplitude. | 9.68 µV | +0.01 % | +0.01 % | −0.07 % | −0.56 % | **Stable** |
| Kurtosis | Peakedness of the amplitude distribution (excess kurtosis). | 0.102 | Δ +0.0000 | Δ −0.0001 | Δ −0.0009 | Δ −0.0039 | **Stable** |
| Hjorth complexity | Hjorth complexity: how much the signal's shape differs from a pure sine wave. | 2.99 | −1.90 % | −7.78 % | −12.42 % | −17.79 % | Stable at 242 Hz; **changed** at 128, 100, 80 Hz |
| Coherence θ | Fp1–Fp2 coherence, 4–8 Hz. | 0.716 | −0.00 % | +0.00 % | −0.00 % | −0.00 % | **Stable** |
| Coherence α | Fp1–Fp2 coherence, 8–13 Hz. | 0.739 | +0.00 % | +0.00 % | −0.00 % | +0.00 % | **Stable** |
| Coherence β | Fp1–Fp2 coherence, 13–30 Hz. | 0.576 | +0.00 % | −0.00 % | −0.00 % | −0.00 % | **Stable** |
| θc | Corrected theta, ln theta − 0.595 ln delta. | 0.446 | Δ +0.0006 | Δ +0.0001 | Δ −0.0000 | Δ +0.0001 | **Stable** |
| βc | Corrected beta (ln beta corrected for delta and gamma). | 1.13 | Δ −0.0000 | Δ −0.0000 | Δ +0.0226 † | unavailable | **Stable** to 100 Hz (attenuated at 100 Hz †); **unavailable** at 80 Hz |
| res_theta | Theta power in a rest recording after the tasks. | – | unavailable | unavailable | unavailable | unavailable | **Unavailable** (dataset has no post-task rest) |
| rTR_theta | Post-task theta divided by baseline theta. | – | unavailable | unavailable | unavailable | unavailable | **Unavailable** (dataset has no post-task rest) |
| rTR_alpha | Post-task alpha divided by baseline alpha. | – | unavailable | unavailable | unavailable | unavailable | **Unavailable** (dataset has no post-task rest) |

### What the table shows

**1. Most features are stable.** The band powers, band ratios and coherences changed
by at most 0.07 % at any rate (RMS: at most 0.56 %, at 80 Hz; spectral entropy: −0.21 % at 100 Hz).
FAA, corrected theta and kurtosis are not ratios, so they are reported as absolute differences: FAA changed by less
than 0.0001, corrected theta by at most 0.0006 and kurtosis by at most 0.0046. For all of these features the
correlation with the 500 Hz values is at least 0.9998 in the primary group. At the device rate of 242 Hz every feature is stable except wavelet entropy.

**2. Hjorth complexity changes with the rate.** It falls by 1.90 % at 242 Hz, 7.78 % at 128 Hz, 12.42 % at 100 Hz
and 17.79 % at 80 Hz (Track A). It still tracks the 500 Hz values closely (r ≥ 0.969), but with a systematic
downward shift, so its value depends on the rate. The reason is that it is built from sample-to-sample
differences, and the size of a difference between neighbouring samples depends on how far apart in time
they are. Part of the fall is also the shorter bandwidth in Track A. Limiting the signal to 0.5–30 Hz (Track B)
reduces it but does not remove it (falls of 0.89 %, 3.78 %, 6.29 % and 9.78 % at the four rates).

**3. Wavelet entropy, as defined, is not comparable across rates.** It rises by 61 %, 116 %, 134 % and 147 % at
242, 128, 100 and 80 Hz. The definition uses four Haar wavelet levels, and each level covers a frequency range that
depends on the sampling rate (for example the final approximation covers 0–7.6 Hz at 242 Hz but 0–2.5 Hz at
80 Hz). The same formula therefore measures different frequency bands at different rates. At 80 Hz it is degraded;
in the eyes-open recordings it is degraded from 242 Hz onward. Compared with ordinary day-to-day variation, the
rate-induced error is 4.0–9.9 times the session-to-session difference for this feature (eyes closed + tasks).

**4. Gamma and other features that need frequencies above 40 Hz cannot be calculated at 80 Hz.** The 80 Hz
Nyquist limit is 40 Hz, but these features use frequencies up to 45 Hz: gamma, corrected beta, the three relative
powers, MWI, high-beta share and both spectral entropies. They are marked unavailable, not zero.

**5. At 100 Hz the same features are computable but attenuated.** Gamma power is 3.11 % lower and corrected beta is shifted by
Δ +0.0226 (absolute difference, ln units). The relative powers and high-beta share shift by +0.10 to +0.12 % (MWI by −0.01 %). All
of these remain within the pre-registered "stable" limits, but the shift is systematic, and larger in the
eyes-open recordings (gamma −3.9 %).

**6. Post-task rest features could not be evaluated.** res_theta, rTR_theta and rTR_alpha need a rest recording
after the tasks. ds004148 has none (rest always comes first). This is a gap in the data and not an effect of the
sampling rate.

**7. Compared with day-to-day variation.** For almost every feature the change caused by resampling is much
smaller than the change between two sessions of the same person: the rate-induced error is below 0.18 times the
session-to-session error. Exceptions: Hjorth complexity (0.14, 0.59, 0.97 and 1.44 times at 242, 128, 100 and 80 Hz)
and wavelet entropy (above). Alpha, theta and beta power and TBR differ by 28–32 % on average between sessions. This
comparison puts the resampling effect in perspective; it is not a measurement noise floor, because the sessions
also differ in real brain state.

### Track B: common 0.5–30 Hz analysis (separate from Track A)

Only features whose Track B result differs from Track A are shown. All other features (δ, θ, α, β, low-β and high-β powers,
band ratios, FAA, RMS, kurtosis, coherences, θc) are stable at every rate in both tracks; see
`results/track_b/feature_comparison_track_b.csv`.

| Feature | What it measures | 500 Hz median | 242 Hz | 128 Hz | 100 Hz | 80 Hz | Interpretation |
|---|---|---|---|---|---|---|---|
| γ power | Power in the 30–45 Hz (gamma) band. | – | unavailable | unavailable | unavailable | unavailable | **Unavailable** (not defined in Track B) |
| βc | Corrected beta (ln beta corrected for delta and gamma). | – | unavailable | unavailable | unavailable | unavailable | **Unavailable** (not defined in Track B) |
| rel_delta | Delta power as a share of total 0.5–30 Hz power. | 0.544 | −0.01 % | +0.00 % | +0.00 % | +0.00 % | **Stable** |
| rel_theta | Theta power as a share of total 0.5–30 Hz power. | 0.203 | +0.03 % | −0.01 % | −0.01 % | −0.00 % | **Stable** |
| rel_alpha | Alpha power as a share of total 0.5–30 Hz power. | 0.116 | +0.01 % | +0.01 % | −0.00 % | −0.01 % | **Stable** |
| MWI | Relative theta / relative alpha, with a 0.5–30 Hz total. | 2.04 | +0.03 % | −0.02 % | −0.01 % | +0.00 % | **Stable** |
| High-beta share | High beta as a share of total 0.5–30 Hz power. | 0.0614 | +0.00 % | −0.01 % | −0.00 % | −0.01 % | **Stable** |
| Spectral entropy | Spread of power across 0.5–30 Hz (0–1). | 0.712 | +0.01 % | +0.00 % | +0.00 % | −0.00 % | **Stable** |
| Wavelet entropy | Substitute: spread of energy over four fixed bands, 0.5–4, 4–8, 8–16, 16–30 Hz (0–1). | 0.807 | +0.01 % | +0.00 % | −0.00 % | −0.00 % | **Stable** |
| Hjorth complexity | Hjorth complexity: how much the signal's shape differs from a pure sine wave. | 2.68 | −0.89 % | −3.78 % | −6.29 % | −9.78 % | Stable at 242 Hz; **changed** at 128, 100, 80 Hz |

**What Track B shows.** Once the signal is limited to frequencies that every rate carries, every feature that exists in Track B except
Hjorth complexity is stable down to 80 Hz, including the relative powers, MWI, high-beta share, spectral
entropy and the fixed-band wavelet entropy. The other Track A problems therefore come from the definitions (frequencies above
30 Hz and rate-dependent wavelet levels), not from the resampling itself. Hjorth complexity is the exception. **Track B features are not equivalent to the original CalmSync
features.** A 0.5–30 Hz total is a different denominator, so relative powers, MWI and spectral entropy take
different values (for example, median rel_delta is 0.544 in Track B and 0.526 in Track A at 500 Hz), and the
fixed-band entropy is a substitute we proposed, not a CalmSync definition. Gamma and corrected beta cannot be
computed in Track B at all.

## 5. Conclusion and limitations

**What the results tell us.** Under good anti-aliasing, most individual CalmSync features are insensitive to the
sampling rate down to 80 Hz. The exceptions are specific and explainable: features that use frequencies above the
Nyquist limit cannot be calculated; features close to the limit are attenuated; and two features, Hjorth
complexity and wavelet entropy, depend on the sampling rate through their definitions. To use a lower rate, those
features would need a fixed-frequency definition (or one fixed rate), and the post-task features need a dataset
with post-task rest.

**What this study does not show.**

* **Digital resampling is not a new device.** All lower rates were created from 500 Hz recordings. This does not
  establish that a physical 80 Hz or 128 Hz EEG device would give equivalent results, because a real device has its
  own analogue filters, converter and noise.
* **Model-level behaviour was not tested.** We did not test model predictions, model performance, prediction
  accuracy or CalmSync scores, and nothing here says how a pretrained model would behave at another rate.
* **Small pilot.** 10 participants (9 for eyes open), from a young single-site sample recorded with a different
  electrode system.
* **The filters were applied at 500 Hz**, not at each device's own rate, and the dataset's own preprocessing
  (notch filter, probable ICA in eyes open) is not fully documented.

**Unresolved feature-definition questions.** The formula reference does not fix these, so we made and
documented a choice for each (`feature_definitions.md`):

1. **Welch settings and scaling** (window type, overlap, power scaling). They change absolute powers and the θc and βc constants.
2. **Spectral entropy:** the frequency range of the bins (0 or 0.5 to 45 Hz) and the log base.
3. **Wavelet entropy:** whether the approximation (A4) is included, and whether the fixed-band version (Track B) is acceptable as a rate-independent replacement.
4. **Coherence:** segment length and overlap (a 4 s window holds only a few 1 s segments).
5. **Hjorth complexity:** whether a rate-independent version (fixed bandwidth or a correction for the sampling interval) is wanted.
6. **Post-task rest:** how res_theta, rTR_theta and rTR_alpha are defined in practice, so a suitable dataset or recording can be chosen.

**Sources.** Wang Y, Duan W, Dong D, Ding L, Lei X (2022), Scientific Data 9:566, doi 10.1038/s41597-022-01607-9; OpenNeuro
ds004148 v1.0.1, doi 10.18112/openneuro.ds004148.v1.0.1. Numbers come from `results/feature_comparison.csv`;
their independent re-calculation is in `results/validation/validation_checks.csv`.
