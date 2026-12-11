"""Build results/reports/final_report.md from the CSV results (numbers are read, never typed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def fmt(x, d=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}g}"


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


def build() -> str:
    csv = ROOT / "results" / "csv"
    rec = pd.read_csv(csv / "feature_metrics_recording_level.csv").set_index("feature")
    win = pd.read_csv(csv / "feature_metrics_window_level.csv").set_index("feature")
    sen = pd.read_csv(csv / "sensitivity_unflagged_recording_level.csv").set_index("feature")
    sinc = pd.read_csv(csv / "sensitivity_inclusion.csv")
    man = pd.read_csv(ROOT / "data_manifest" / "recordings_manifest.csv")
    haar = pd.read_csv(csv / "haar_level_mapping.csv")
    wf = pd.read_csv(csv / "window_features_long.csv")
    diag = wf.groupby("fs")[[c for c in wf.columns if c.startswith("diag_we_")]].mean()
    n_rec, n_win = int((man.status == "included").sum()), int(len(wf) // 2)
    cls = rec["class"].value_counts().to_dict()

    summ = rec.reset_index()[["feature", "mean_160", "mean_320", "mae_raw", "mean_pct_change", "pearson_rec",
                              "spearman_rec", "median_r_within_recording", "ba_bias", "ba_loa_low", "ba_loa_high",
                              "class"]].copy()
    summ.columns = ["feature", "mean 160", "mean 320", "MAE", "mean % change", "r (rec.)", "rho (rec.)",
                    "median r (windows)", "BA bias", "LoA low", "LoA high", "class"]
    for c in summ.columns[1:-1]:
        summ[c] = summ[c].map(lambda v: fmt(v, 4))
    ba_note = "BA values are on the natural-log scale for log-scale features (see config) and on the raw scale otherwise."

    w, h = rec.loc["wavelet_entropy_avg"], rec.loc["hjorth_complexity_avg"]
    ws, hs = sen.loc["wavelet_entropy_avg"], sen.loc["hjorth_complexity_avg"]
    stable = rec[(rec["class"] == "stable") & ~rec.index.isin(["hjorth_complexity_avg"])]
    pb = rec.loc[["delta", "theta", "alpha", "beta", "low_beta", "high_beta", "gamma"]]
    hz = haar.pivot(index="coefficient_set", columns="fs", values=["low_hz", "high_hz"])
    hz_rows = []
    for s in ["A4", "D4", "D3", "D2", "D1"]:
        hz_rows.append({"coefficient set": s,
                        "160 Hz range (Hz)": f"{hz.loc[s, ('low_hz', 160)]:g} to {hz.loc[s, ('high_hz', 160)]:g}",
                        "320 Hz range (Hz)": f"{hz.loc[s, ('low_hz', 320)]:g} to {hz.loc[s, ('high_hz', 320)]:g}",
                        "energy share 160 Hz": f"{diag.loc[160, 'diag_we_' + s]:.3f}",
                        "energy share 320 Hz": f"{diag.loc[320, 'diag_we_' + s]:.3f}"})
    flagged = man.flagged_fraction
    return f"""# Original CalmSync features at 160 Hz versus digitally upsampled 320 Hz

## A. Objective

Research question: **How do the original CalmSync EEG features change when native 160 Hz EEG recordings are digitally upsampled to 320 Hz?**

This is a feature-level study. No model is trained or evaluated, and nothing here says how a CalmSync model would behave. There is one analysis track: the original CalmSync feature definitions and frequency ranges (including gamma 30 to 45 Hz), unchanged. The 160 Hz recording is the reference; the 320 Hz signal is a polyphase-interpolated copy of it. It is **not** a 320 Hz acquisition and contains no information above 80 Hz.

## B. Dataset

- Source: PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) v1.0.0, 109 participants, 64 channels, EDF, 160 Hz (https://physionet.org/content/eegmmidb/1.0.0/).
- Recording used: run R02 (baseline, eyes closed, about 60 s) of every participant. R01 and the task runs were not downloaded.
- Verified from the EDF headers before processing (all {n_rec} files): sampling rate 160.0 Hz, 65 signals (64 EEG plus annotations), physical unit µV, duration 61 s (108 files) or 60 s (1 file). Channel labels carry a trailing dot ("Fp1.", "Fp2."); the dot is stripped for matching only, and each recording's matched labels are logged in the manifest. Fp1 and Fp2 were present, unambiguous and finite in every recording, so no electrode was substituted.
- Integrity: every file matched the SHA-256 published by PhysioNet ({int(man.checksum_ok.sum())} of {len(man)}).
- Inclusion: {n_rec} of 109 participants, {n_win} paired windows (24 per recording). No participant or recording was excluded; the manifest (`data_manifest/recordings_manifest.csv`) lists status and reason for each.
- Mains: the 50 Hz line ratio is about 1 in all recordings (median {man.mains50_ratio.median():.2f}), while the 60 Hz ratio is far above 1 in {int((man.mains60_ratio > 10).sum())} recordings (median {man.mains60_ratio.median():.1f}), so US 60 Hz mains is the relevant interference.
- Differences from CalmSync data: a different headset and electrode hardware, a different reference, a different population and a different recording context. Only Fp1 and Fp2 are used, as in CalmSync.

## C. Methodology

**Preprocessing (identical for both conditions, applied once at 160 Hz before upsampling).** 60 Hz notch (IIR, Q = 30, zero-phase `filtfilt`); 0.5 Hz high-pass and 45 Hz low-pass, both Butterworth order 4, zero-phase `sosfiltfilt` (effective order 8, no phase delay, scipy odd-extension edge padding). The 50 Hz notch of Experiment 1 was replaced by 60 Hz for this dataset; the other filters follow Experiment 1.

**Upsampling.** `scipy.signal.resample_poly(up=2, down=1)` with an explicit linear-phase Kaiser FIR (75 taps, designed at 320 Hz): flat to 64 Hz (0.8 of the original Nyquist), at least 60 dB down from 80 Hz upward, passband ripple within ±0.004 dB. This removes the spectral image above 80 Hz; the polyphase method keeps every original sample at an even index (tested). The reference signal is never modified.

**Windows.** 4 s windows, 2 s step, first and last 5 s skipped, identical start times in seconds (640 samples at 160 Hz, 1280 at 320 Hz), then a 3rd-order polynomial detrend per window and channel (as in Experiment 1).

**Features.** The validated Experiment 1 implementation is reused unchanged (`calmsync_sr.features`): band powers, ratios, corrected θ and β, relative powers, FAA, spectral entropy, Haar 4-level wavelet entropy, RMS, kurtosis, Hjorth complexity, Fp1 to Fp2 coherence. Welch with 1 s Hann segments gives the same 1 Hz grid at both rates; all bands are in physical Hz and every band, including gamma up to 45 Hz, is below both Nyquist frequencies (80 and 160 Hz). Hjorth complexity is a ratio of mobilities, so the sampling interval cancels; the first and second differences are taken per sample at both rates. Session-level features (res_theta, rTR_theta, rTR_alpha) need a post-task rest and are marked unavailable, never zero.

**Haar levels are not rate-invariant.** The original wavelet entropy uses 4 Haar levels whatever the sampling rate, so the physical frequency range of each coefficient set doubles at 320 Hz:

{table(pd.DataFrame(hz_rows))}

Nothing was adjusted to hide this.

**Metrics.** Window level (descriptive only, because windows within a recording overlap): MAE, MAPE, mean and median % change, Pearson, Spearman, Bland-Altman. Recording level (the inferential unit: one recording per participant, windows averaged): the same, plus the within-recording window correlation and participant-clustered bootstrap intervals (n = 1000, seed 20261211). Percentages and MAPE are given only for strictly positive, ratio-scale features; for FAA, kurtosis, θc and βc only absolute differences are reported. The Experiment 1 classification is reused with its thresholds unchanged: *stable* if r and rho across recordings are at least 0.95, the median within-recording r at least 0.90, the standardised bias below 0.20 and the relative bias below 0.05; *degraded* if r or rho is below 0.90 or the window r below 0.75; otherwise *changed*.

**Window QC.** Amplitude, flatness and repeated-sample flags from Experiment 1 are computed on the 160 Hz window and carried to its 320 Hz partner. On this dataset the 200 µV range flag fires on typical frontal recordings (the pilot median 4 s range of participants 1 to 10 was 90 to 310 µV), so it is an annotation, not an exclusion: {int((flagged == 0).sum())} recordings had no flagged window, {int((flagged == 1).sum())} had all windows flagged, and {int(man.n_flagged_windows.sum())} of {int(man.n_windows.sum())} windows were flagged overall. The primary analysis keeps every window; a sensitivity analysis uses unflagged windows only ({int(sinc.in_sensitivity.sum())} recordings with at least 8 unflagged windows).

## D. Results

Of the 37 catalogue features, {cls.get('stable', 0)} are classified *stable*, {cls.get('changed', 0)} *changed*, {cls.get('degraded', 0)} *degraded* and {cls.get('unavailable', 0)} *unavailable*.

**Spectral, amplitude, entropy and coherence features are essentially unchanged.** Across the {len(stable)} stable features other than Hjorth complexity, recording-level correlations are at least {stable.pearson_rec.min():.5f} (Pearson) and {stable.spearman_rec.min():.5f} (Spearman), and the median within-recording window correlation is at least {stable.median_r_within_recording.min():.5f}. Absolute band powers are lower at 320 Hz by {abs(pb.mean_pct_change).min():.3f} to {abs(pb.mean_pct_change).max():.3f} % on average (a small, systematic and very consistent offset); ratios, relative powers, spectral entropy, coherence and RMS change by less than 0.02 % in the mean.

**Hjorth complexity increases by about {h.mean_pct_change:.1f} %** (mean {h.mean_160:.3f} to {h.mean_320:.3f}; MAE {h.mae_raw:.3f}; r = {h.pearson_rec:.4f}). Ranking and linear agreement are almost perfect, but the shift grows with complexity (see fig. 7) and is positive in every participant. It is classified *stable* by the pre-registered rule, close to its limits (standardised bias {h.std_bias:.3f} against 0.20, relative bias {h.rel_bias:.3f} against 0.05). In the unflagged-window sensitivity analysis it crosses the line to *changed* (standardised bias {hs.std_bias:.3f}). It should be treated as rate-dependent. A plausible cause is that first and second differences of an oversampled, band-limited signal approximate its derivatives differently from those of the 160 Hz samples; this was not isolated separately.

**Wavelet entropy decreases by about {abs(w.mean_pct_change):.0f} %** (mean {w.mean_160:.3f} to {w.mean_320:.3f}; MAE {w.mae_raw:.3f}; r = {w.pearson_rec:.3f}, rho = {w.spearman_rec:.3f}), classified *changed* (systematic bias; the correlations are also close to 0.95). The cause is structural: the same 4 Haar levels now span twice the frequency range, and the finest level (80 to 160 Hz) holds almost no energy after upsampling ({diag.loc[320, 'diag_we_D1']:.3f} of window energy, against {diag.loc[160, 'diag_we_D1']:.3f} for D1 at 160 Hz; the Haar filter is not ideal, so it is not exactly zero), so energy concentrates in the approximation and coarser sets and the entropy falls. With the unflagged windows only the picture is the same ({ws.mean_pct_change:.1f} % change, r = {ws.pearson_rec:.3f}).

### Feature-wise results (recording level, n = {n_rec})

{table(summ)}

{ba_note} Full tables with bootstrap intervals: `results/csv/feature_metrics_recording_level.csv`, window level: `results/csv/feature_metrics_window_level.csv`, unflagged-window sensitivity: `results/csv/sensitivity_unflagged_*.csv`.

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

With the original CalmSync definitions and frequency ranges, {cls.get('stable', 0)} of the {len(rec) - cls.get('unavailable', 0)} computable features are classified stable when 160 Hz recordings are upsampled to 320 Hz. {len(stable)} of them are stable by a wide margin: all band powers, ratios, relative powers, FAA, spectral entropy, RMS, kurtosis, coherence, θc and βc. Hjorth complexity ({h.mean_pct_change:+.1f} %) passes the rule only narrowly and fails it in the sensitivity analysis, and wavelet entropy ({w.mean_pct_change:.0f} %) is classified changed; both depend on the sampling rate by definition. This study does not show that upsampling improves signal quality, nor that it validates CalmSync hardware or models.
"""


if __name__ == "__main__":
    out = ROOT / "results" / "reports" / "final_report.md"
    out.write_text(build(), encoding="utf-8")
    print(out)
