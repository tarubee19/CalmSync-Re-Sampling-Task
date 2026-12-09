# Analysis plan (fixed before the results were seen)

Written on 2026-12-09, before any multi-rate feature value was computed on real data. The only
real-data feature values seen before this plan were the earlier QC smoke test (sub-01, two
recordings), whose values were not analysed. All thresholds are in `configs/phase3.yaml`.
Any change after results exist is logged in `decisions.md`.

## 1. Question

How do the individual CalmSync features change when the same ds004148 recordings are processed
at 500 Hz (reference) and after resampling to 242, 128, 100 and 80 Hz? Resampling a 500 Hz
recording is **not** the same as recording at a lower rate on a device: the device's own analogue
filters, ADC and on-device filtering at its own rate are not reproduced (limitations.md, item 11).

## 2. Data

* **Primary set:** the 49 recordings retained by QC (10 participants, session 1).
  QC decisions are frozen in `configs/phase2_recording_decisions.csv`; the QC re-run
  must reproduce them exactly or the run stops.
* **Groups, never pooled:** eyes closed + tasks (eyesclosed, mathematic, memory, music; 40
  recordings) is the primary group; eyes open (9 recordings) is classified separately (D22).
* **Windows:** 144 per recording at identical start times at every rate (D19). Primary analysis
  uses windows not flagged by QC; flags are set once at 500 Hz, so every rate uses the
  same windows.
* **Pipeline:** The QC pipeline is unchanged (D17–D21), both tracks. Track A = CalmSync definitions; Track B
  = everything restricted to 0.5–30 Hz, with the wavelet-entropy proxy (P3). Tracks are analysed
  and reported separately and never combined.

## 3. Pre-experiment checks run before the comparison

| Item | What is done | How it can change conclusions |
| --- | --- | --- |
| 50 Hz notch | Whole experiment repeated without the CalmSync notch (`no_notch` variant); notch effect at 500 Hz reported per feature; classification repeated. | If any feature × rate × track class differs between variants, it is listed. Primary stays `primary` (D23) unless the notch is shown to change a conclusion, which would be reported, not silently adopted. |
| sub-10 ~30 Hz peak | Peak frequency and prominence (dB above 22–25 / 35–38 Hz flanks; Welch 4 s segments, 0.25 Hz) in every pilot recording; share of β, high β and γ power within ±1 Hz of the peak; classification repeated without sub-10. | Class changes without sub-10 are listed. |
| sub-04 eyes open | Excluded from the primary analysis (D24). Eyes-open classification repeated including it. | Class changes are listed. |
| Eyes open vs others | Separate groups throughout; per-condition metrics also reported. | — |

## 4. Metrics (per feature × target rate × track × group)

Reference = the same windows at 500 Hz, same track, same variant.

* **Recording level (primary unit).** Each recording contributes one value per rate: the mean of
  its windows. Reported: n recordings, n participants, mean signed difference (bias), MAE, relative
  change, Pearson r, Spearman ρ, Bland–Altman bias and 95 % limits of agreement (bias ± 1.96 SD of
  differences), Lin's concordance correlation coefficient.
* **Window level, within recording.** For each recording: bias, MAE and Pearson r over its
  windows. Summarised across recordings by the median (and 10th–90th percentile). Windows are not
  treated as independent observations anywhere.
* **Participant level.** For each participant: mean bias and MAE over their recordings, median
  within-recording r. One row per participant × feature × rate × track × group.
* **Per condition.** Recording-level metrics within each condition (n = 9–10; descriptive only).
* **Scale.** Strictly positive ratio-scale features (band powers, relative powers, ratios, RMS,
  Hjorth complexity) are compared on the natural-log scale for r, bias, LoA and the
  classification; raw-scale metrics are also reported. Relative change = geometric mean of
  target/reference − 1 (in %), reported for every strictly positive feature. It is not defined for
  FAA, kurtosis, θc and βc (can be zero or negative, or are already logarithms).
* **Uncertainty.** 95 % participant-clustered bootstrap intervals (participants resampled with
  replacement, 1000 resamples, seed 20261208) for recording-level bias, r, ρ and CCC.

## 5. Stability classification (fixed before results)

Applied to the primary group with the primary variant and unflagged windows, and repeated
unchanged for eyes open and for every sensitivity analysis.

| Class | Rule |
| --- | --- |
| **Unavailable** | Availability status is `unavailable_above_nyquist`, `not_defined_in_track` or `unavailable_no_post_task_rest` (QC rules, D20). No values are computed or filled. |
| **Degraded** | r_rec < 0.90 **or** ρ_rec < 0.90 **or** r_win < 0.75 |
| **Stable** | r_rec ≥ 0.95 **and** ρ_rec ≥ 0.95 **and** r_win ≥ 0.90 **and** std_bias < 0.20 **and** (log-scale features) rel_bias < 5 % |
| **Changed** | Computable, neither degraded nor stable. The reason column says which: `systematic_bias` (std_bias ≥ 0.20 or rel_bias ≥ 5 %) and/or `moderate_precision` (precision between the two thresholds). |

Definitions: r_rec and ρ_rec are correlations of recording means between target and 500 Hz;
r_win is the median over recordings of the within-recording correlation of window values;
std_bias = |bias of recording means| / SD of the 500 Hz recording means across the group;
rel_bias = |geometric-mean ratio − 1|.

Why these thresholds:

* **Correlation is never enough.** A feature with r = 0.99 and a 30 % offset is "changed", not
  "stable": both precision and bias must pass.
* **0.95 / 0.90 for recording-level correlation** follow common method-comparison bands for
  concordance (≥ 0.95 substantial; < 0.90 poor, McBride 2005). Spearman is required too so that a
  few extreme recordings cannot carry the result.
* **Window level 0.90 / 0.75**: CalmSync reports features per window, so the device-relevant
  question is whether window-to-window values track the reference. 0.75 is the usual lower bound
  of "good" reliability (Koo & Li 2016); 0.90 of "excellent".
* **std_bias < 0.20**: a shift smaller than one fifth of the between-recording spread (Cohen's
  "small" effect) is treated as negligible for ranking people or conditions.
* **rel_bias < 5 %** for ratio-scale features: a systematic multiplicative change of 5 % or more is
  treated as measurable regardless of between-person spread, because fixed thresholds and
  personal baselines in CalmSync would shift by that much.
* Classification uses point estimates; bootstrap intervals are reported alongside. With 10
  participants, cells near a threshold are flagged (`near_threshold` when any criterion's 95 %
  interval crosses the threshold that decided the class) rather than re-classified.
* Status notes from the feature framework (`attenuated_near_nyquist`, `bandwidth_reduced`,
  `level_mapping_differs`) are attached to the class. Track A wavelet entropy at reduced rates is
  computed exactly as defined, but its Haar levels cover different frequencies, so it is reported
  as a different quantity even where its numbers agree.

## 6. Test–retest comparison (descriptive)

* Sessions 2 and 3 of the same 10 participants and 5 conditions (100 recordings, 300 annex files,
  3.66 GB) are downloaded from OpenNeuro S3, verified against MD5 keys from the commit-verified
  v1.0.1 mirror (`configs/retest_manifest_v1.0.1.csv`), kept on Colab local disk, and run through
  the identical QC rules and pipeline at 500 Hz (both tracks, primary variant). Session-1
  exclusions and QC-excluded retest recordings are left out.
* **Session-to-session difference** = session k (2 or 3) minus session 1, same participant and
  condition, at 500 Hz. Recording level: difference of recording means. Window level: window i of
  session k vs window i of session 1 (same position in the recording; there is no time-locked
  brain state across sessions).
* **Comparison:** ratio = rate-induced MAE (target vs 500 Hz, session 1) / session-to-session MAE,
  same scale (log for log-scale features), recording level; also window level. Described as
  "well below" (< 0.25), "below" (0.25–1) or "at or above" (≥ 1) test–retest variability.
* **Interpretation:** test–retest variability includes real changes in brain state, alertness,
  electrode contact and recording conditions between days. It is not a measurement-noise floor
  (D8). A rate-induced change below it is small relative to day-to-day change in the same person;
  it is not proof that the change is negligible for every use.

## 7. What this analysis does not do

No models, no CalmSync scores, no calibration values or personal baselines, no filling of
unavailable values, no clinical interpretation, no other datasets.
