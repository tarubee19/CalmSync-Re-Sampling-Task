# Frontal-channel (Fp1, Fp2) QC report

Colab run `20261209T052134Z`, 2026-12-09. Status COMPLETE.
Machine outputs (kept on Google Drive, not in this repository): `runs/20261209T052134Z/qc/` (`qc_table.csv`, `recording_decisions.csv`,
`frontal_channel_qc.csv`, `window_flags.csv`, `psd_fp1_fp2_all_recordings.png`, `trace_*.png`).

## Result

49 of 50 pilot recordings are retained for the multi-rate comparison; 1 is excluded by the pre-specified rule.

| Decision | Recordings |
| --- | --- |
| retain (no flagged window) | 35 |
| retain_with_window_flags | 14 |
| exclude | 1 (sub-04 eyes open) |

* Raw files: 315 of 315 re-verified against the v1.0.1 checksums before QC.
* Windows flagged: 61 of 5,760 (1.1 %) in eyes closed and tasks; 156 of 1,440 (10.8 %) in eyes open.
  Every flag is a peak-to-peak > 200 µV; no window was flat or had an identical-value run.
* No Fp1/Fp2 channel was flat, had non-finite values, or had more than 5 identical consecutive samples.

## Rules (fixed before the data were inspected; `configs/preprocessing.yaml`)

* Window flag: peak-to-peak > 200 µV, SD < 0.5 µV, or ≥ 50 identical samples (0.1 s), on Fp1 or Fp2,
  Track A conditioned signal at 500 Hz, analysis windows only (5–295 s).
* Exclude a recording only if Fp1 or Fp2 is flat, or more than 50 % of windows are flagged.
* Flags on channels other than Fp1/Fp2 never exclude a recording.

## Review of every channel flagged during dataset verification

| Recording | Channel | Verification issue | Decision | Reason |
| --- | --- | --- | --- | --- |
| sub-03 memory | Fp2 | High SD (211 µV) | Retain | No flagged window after conditioning: the high raw SD is slow drift/offset, removed by the 0.5 Hz high-pass |
| sub-03 music | Fp2 | High SD (207 µV) | Retain | Same as above |
| sub-06 eyes open | Fp1, Fp2 | High SD (220, 218 µV) | Retain with window flags | 51 of 144 windows (35 %) contain large transients; below the 50 % limit |
| sub-09 eyes open | Fp1, Fp2 | High SD (265, 336 µV) | Retain with window flags | Only 2 windows flagged after conditioning; high raw SD is slow drift |
| sub-03 memory | F6, F8 | High SD | Retain recording | Not a CalmSync channel |
| sub-03 music | F8 | High SD | Retain recording | Not a CalmSync channel |
| sub-04 mathematic | TP9 | High SD; 8 s identical-value run | Retain recording | Not a CalmSync channel; Fp1/Fp2 clean (0 flagged windows) |
| sub-06 eyes open | AF7 | High SD | Retain recording | Not a CalmSync channel |
| sub-07 eyes closed | C1 | High SD | Retain recording | Not a CalmSync channel |
| sub-09 eyes closed | TP7 | High SD | Retain recording | Not a CalmSync channel |
| sub-09 eyes open | Fpz, AF4, AF8 | High SD | Retain recording | Not CalmSync channels |

## Findings from QC

| Recording | Channel | Issue | Decision | Reason |
| --- | --- | --- | --- | --- |
| sub-04 eyes open | Fp1, Fp2 | Repeated positive transients of 150–280 µV on both channels (blink-like) in 77 of 144 windows (53 %) | **Exclude** | Pre-specified > 50 % rule. Borderline; the multi-rate comparison reports a sensitivity analysis including it |
| sub-03 eyes open | Fp1, Fp2 | 24 windows (17 %) with large transients | Retain with window flags | Below limit |
| sub-02 music | Fp1, Fp2 | 23 windows (16 %) with large transients, mostly in the first 25 s and around 85–95 s and 185–210 s | Retain with window flags | Below limit |
| 11 other recordings | Fp1/Fp2 | 2–9 flagged windows each | Retain with window flags | Below limit |
| sub-10, all conditions | Fp1, Fp2 | Narrow spectral peak near 30 Hz (visual inspection of the PSD figure) | Retain; note | Physiological or environmental origin unknown. Sits on the β/γ boundary (the 30 Hz bin belongs to both bands); within the flat passband at every rate |
| All 50 recordings | Fp1, Fp2 | Deep notch at 50 Hz in the stored data: 49–51 Hz density is 20.6 dB (median) below 40–60 Hz | Note | A 50 Hz notch was applied before sharing, although the sidecars declare no software filters |
| All 50 recordings | Fp1, Fp2 | Large slow offsets in stored data (channel means −296 to +337 µV; raw SD median 60 µV vs 9.5 µV robust SD after conditioning) | Note | Stored data are not high-pass filtered to EEG standards; the 0.5 Hz high-pass removes this |

## Eyes open versus the other conditions

Eyes open is kept separate (decision D22). Besides the one-dimensional rank deficit found during dataset verification:

* Blink-like transients are still present in several eyes-open recordings (sub-04, sub-06, sub-03), so
  whatever was removed did not remove all blink activity. This weakens, but does not rule out, the
  reading that the removed dimension was an eye component.
* Eyes-open recordings show a shallower 50 Hz notch in the PSD figure than the other conditions,
  another sign that they were processed differently.
* Median shares of 0.5–45 Hz power: delta 0.56–0.60 (eyes open) vs 0.74 (others); gamma 0.05–0.06 vs
  0.016–0.018. Delta dominates frontal power everywhere, as the CalmSync reference expects for Fp1/Fp2.

## What this means for the comparison

* Use 49 recordings: 9 eyes open and 40 eyes closed/task.
* Primary analysis: all windows of retained recordings. Sensitivity analyses: (a) without flagged
  windows, (b) including sub-04 eyes open.
* Report eyes open separately from the other four conditions.
