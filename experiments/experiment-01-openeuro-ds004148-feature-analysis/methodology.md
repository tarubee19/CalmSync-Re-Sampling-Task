# Preprocessing methodology

Status: **final** (2026-12-09). Parameters live in
`configs/preprocessing.yaml`; code in `src/calmsync_sr/preprocessing.py`, `features.py`, `qc.py`.

The experiment changes one thing: the sampling rate. Every other step is identical for every
recording, every rate and both analysis tracks, and every step is listed below in the order it runs.

## 1. What CalmSync documents, what we know about ds004148, and what we decided

| Step | CalmSync formula reference | ds004148 | Decision for this experiment |
| --- | --- | --- | --- |
| Device and channels | BrainLink Dual, Fp1 and Fp2, ~240 Hz (242 Hz) | 61-channel gel cap, Fp1 and Fp2 present, 500 Hz, float32 µV | Use Fp1 and Fp2 only, at 500 Hz as stored |
| Reference | Not documented | FCz declared; signal diagnostics consistent with it | Keep FCz as recorded (D6). No re-referencing |
| Counts to µV | (counts − median) × 0.9766 | Already µV | Not applicable |
| Acquisition filters | Not documented | Unknown: no amplifier table in any header; MNE's 0/250 Hz are software defaults | Treated as unknown; nothing assumed |
| Detrend | 3rd-order polynomial removed (scope not stated) | — | Per 4 s window, per channel, after filtering and resampling |
| Notch | 50 Hz, Q 30 | 50 Hz mains | 50 Hz, Q 30, zero-phase, at 500 Hz, before resampling |
| High-pass | 0.5 Hz, Butterworth order 4 (phase not stated) | — | 0.5 Hz, Butterworth 4, zero-phase (`sosfiltfilt`), at 500 Hz |
| Low-pass | 45 Hz, Butterworth order 4 | — | Track A: 45 Hz, Butterworth 4, zero-phase, at 500 Hz. Track B adds a 30 Hz FIR (below) |
| Artifact gate | detach > head movement > walking > EMG > blink > clean; thresholds not documented | No device motion or contact signals | Not reproduced. Windows are flagged (section 5), never removed silently |
| Window | 4 s, 2 s step | 300 s recordings | 4 s, 2 s step, same start times at every rate; first and last 5 s unused |
| Spectrum | Welch, 1 s segments (`nperseg = round(fs)`), trapezoid, inclusive band edges | — | As documented; Hann window and 50 % overlap (scipy defaults; not documented by CalmSync) |
| Baseline | Whole clean resting recording (labels) or first ~30 clean windows (app) | Eyes-open and eyes-closed rest before tasks | Not used here: individual features only, no z-scores |

## 2. Order of operations

For each recording (Fp1 and Fp2, µV, 500 Hz, FCz reference):

1. **Re-verify** the raw files against the frozen v1.0.1 checksums (`configs/pilot_manifest_v1.0.1.csv`).
2. **Notch** 50 Hz, Q = 30 (`scipy.signal.iirnotch` + `filtfilt`).
3. **High-pass** 0.5 Hz, Butterworth order 4, zero-phase (`butter(..., output="sos")` + `sosfiltfilt`).
4. **Low-pass** 45 Hz, Butterworth order 4, zero-phase. *(Track A output.)*
5. *(Track B only)* **Low-pass FIR**: Kaiser, linear phase, 909 taps at 500 Hz; flat to 30 Hz
   (−0.3 dB at 30 Hz including step 4), −6 dB at 31 Hz, ≥ 60 dB from 32 Hz; applied centred (zero delay).
6. **Resample** to 242, 128, 100 and 80 Hz with `scipy.signal.resample_poly` and our own anti-alias
   FIR (section 3). The 500 Hz condition is the conditioned signal itself.
7. **Window**: 4 s windows starting at 5, 7, …, 291 s (144 windows for a recording of approximately 300 s). Start
   samples are `t × fs`, which is a whole number at every rate; the code refuses otherwise.
8. **Detrend** each window and channel with a least-squares cubic polynomial.
9. **Features** per window (section 4).

Steps 2–5 run once, at 500 Hz, so the filters are identical for every rate. A 50 Hz notch cannot be
designed at 100 Hz (50 Hz is the Nyquist frequency) and a 45 Hz low-pass cannot exist at 80 Hz;
filtering at each target rate would therefore make the filters differ between rates and confound the
comparison. Consequence: this is not an emulation of a device that filters at its own rate (see
`limitations.md`).

No filter is applied twice: the only filters are the notch, the high-pass, the 45 Hz low-pass, the
Track B FIR, and the anti-alias FIR inside resampling.

## 3. Resampling and anti-aliasing

scipy's default `resample_poly` filter is only −6 dB at the new Nyquist frequency and about −23 dB just
above it, so content near Nyquist would fold back into the analysis bands (for example, at 80 Hz a 50 Hz
component folds onto 30 Hz). We therefore pass our own filter, designed the same way for every rate:

| Target | up/down | Nyquist | Flat (< 0.1 dB) to | ≥ 60 dB from | FIR taps (at 500·up Hz) |
| --- | --- | --- | --- | --- | --- |
| 242 Hz | 121/250 | 121 Hz | 96.8 Hz | 121 Hz | 9,065 |
| 128 Hz | 32/125 | 64 Hz | 51.2 Hz | 64 Hz | 4,533 |
| 100 Hz | 1/5 | 50 Hz | 40.0 Hz | 50 Hz | 183 |
| 80 Hz | 4/25 | 40 Hz | 32.0 Hz | 40 Hz | 909 |

Kaiser window, odd length and symmetric, so `resample_poly` keeps t = 0 aligned. Tests check flat
passbands, ≥ 55 dB rejection of tones above Nyquist (where taking every nth sample would alias at full
amplitude), sub-0.1 % waveform error against the analytic signal, and impulse position.

## 4. Two analysis tracks

* **Track A — as defined.** Every feature computed exactly as the formula reference defines it
  (total power 0.5–45 Hz). A feature is computed only if all its frequencies are below Nyquist.
* **Track B — common frequency support.** The same formulas restricted to 0.5–30 Hz, which every rate
  down to 80 Hz carries unchanged. Total power is 0.5–30 Hz; gamma and βc do not exist in Track B;
  wavelet entropy is replaced by a frequency-defined proxy (section 4.2). Differences between rates in
  Track B are due to resampling and discretisation, not to lost frequency content.

### 4.1 Feature availability rules

| Status | Meaning |
| --- | --- |
| ok | Computed as defined; every needed frequency is in the flat passband |
| attenuated_near_nyquist | Needed frequencies are below Nyquist but above 0.8 × Nyquist; computed, values attenuated |
| bandwidth_reduced | Time-domain feature whose input bandwidth is narrower than at 500 Hz |
| level_mapping_differs | 4-level Haar wavelet: levels cover different frequencies at each rate |
| unavailable_above_nyquist | A needed frequency is at or above Nyquist; not computed (NaN) |
| not_defined_in_track | Gamma and βc in Track B |
| unavailable_no_post_task_rest | res_theta, rTR_theta, rTR_alpha (ds004148 has no post-task rest) |

Track A by rate (Track B: every feature `ok` at every rate, except gamma and βc `not_defined_in_track`):

| Feature | 500 | 242 | 128 | 100 | 80 |
| --- | --- | --- | --- | --- | --- |
| δ θ α β, low β, high β | ok | ok | ok | ok | ok |
| γ (30–45 Hz), βc | ok | ok | ok | attenuated | **unavailable** |
| rel_delta, rel_theta, rel_alpha_avg, MWI, high_beta_share | ok | ok | ok | attenuated | **unavailable** |
| spectral entropy (≤ 45 Hz) | ok | ok | ok | attenuated | **unavailable** |
| EI, TBR, arousal, fatigue, alpha_share, theta_alpha, low_high_beta, stress_index | ok | ok | ok | ok | ok |
| FAA, coh_theta, coh_alpha, coh_beta, θc | ok | ok | ok | ok | ok |
| RMS, kurtosis, Hjorth complexity | ok | ok | ok | bandwidth reduced | bandwidth reduced |
| wavelet entropy (Haar, 4 levels) | levels differ | levels differ | levels differ | levels differ | levels differ |
| res_theta, rTR_theta, rTR_alpha | unavailable | unavailable | unavailable | unavailable | unavailable |

The full machine-readable table is written by every run (`smoke_test/feature_availability.csv`).

### 4.2 Wavelet entropy

A 4-level Haar decomposition splits the spectrum at fs/4, fs/8, fs/16 and fs/32, so the same "level"
is a different frequency range at each rate (at 500 Hz the deepest detail is 15.6–31 Hz; at 80 Hz it
is 2.5–5 Hz). Track A keeps the documented definition and labels every value `level_mapping_differs`:
it describes what a device at that rate would report, not a comparable quantity. Track B uses a
frequency-defined proxy: entropy of relative power in fixed bands 0.5–4, 4–8, 8–16 and 16–30 Hz,
normalised by log2(4). The proxy is our construction, not CalmSync's definition (proposal P3).

## 5. Quality control

QC describes and flags; it does not clean.

* **Window flags** are computed once per recording on the Track A conditioned 500 Hz signal, for the
  exact analysis windows: peak-to-peak > 200 µV on Fp1 or Fp2 (`high_amplitude`), SD < 0.5 µV
  (`flat`), or ≥ 50 identical consecutive samples (`identical_run`). Each flag stays with its window
  index at every rate, so rate comparisons stay paired.
* **Recording decisions**: exclude only if Fp1 or Fp2 is flat over the recording, or more than 50 % of
  analysis windows are flagged. Otherwise retain; recordings with any flagged window are marked
  `retain_with_window_flags`. Flags on other channels (TP9, C1, TP7, F6, F8, AF7, AF4, AF8, Fpz) never
  exclude a recording, because CalmSync features use only Fp1 and Fp2.
* **Condition groups**: eyes open (`eyes_open_possible_ica`) is kept separate from the other four
  conditions (`eyes_closed_and_tasks`), because all ten pilot eyes-open recordings, and no others,
  show a one-dimensional rank deficit consistent with (not proof of) the published ICA step.

The primary analysis uses all retained windows; a sensitivity analysis drops flagged
windows. Both use identical windows at every rate.

## 6. Choices where the formula reference is silent

| Item | Choice | Why |
| --- | --- | --- |
| Filter phase | Zero-phase (forward-backward) | Offline analysis; no phase distortion between channels |
| Detrend scope | Per window, after filtering | Features are defined per window |
| Welch window, overlap | Hann, 50 % | scipy defaults; 7 segments per 4 s window |
| Band coherence | Mean magnitude-squared coherence over the band's bins | Single value per band |
| Inclusive edges | Bins at shared edges belong to both bands | As documented; trapezoid sums of adjacent bands still equal the total |
| rel_X, high_beta_share | Ratio per channel, then averaged | Matches "rel_X … averaged over channels" |
| EI, TBR, other ratios | Ratios of channel-averaged powers | Matches "(avg powers)" |
| Spectral entropy bins | 1–45 Hz (Track A), 1–30 Hz (Track B), log2 | "≤ 45 Hz", 1 Hz bins at every rate |
| Wavelet entropy | Energy over A4 and D4–D1 (5 sets), log2(5) | "Entropy of energy across levels" |
| Hjorth derivative | First difference | Complexity is a ratio, independent of derivative scaling |
| Kurtosis | Excess (Fisher), biased estimator | "4th standardised moment (excess)" |
| Logs, units | Natural log; powers in µV² | θc, βc, FAA as written; constants were fitted on the device |
| Edge margin | First and last 5 s unused | Filter start-up transients |
