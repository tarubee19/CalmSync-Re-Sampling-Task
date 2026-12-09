"""Frontal-channel (Fp1, Fp2) quality control.

QC describes and flags; it does not clean. No artifact removal is applied.

* Recording level, on the stored data (500 Hz, unfiltered) and on the Track A
  conditioned signal: amplitude, offset, flat or identical-value segments,
  non-finite values, line-noise ratio and band shares.
* Window level, on the Track A conditioned 500 Hz signal, for the exact analysis
  windows: peak-to-peak, flat and identical-run flags. Flags are attached to the
  window and carried unchanged to every rate, so rate comparisons stay paired.

Recording decisions follow fixed rules in configs/preprocessing.yaml:
exclude a channel only if it is flat over the recording, or if more than half of
its analysis windows are flagged. Everything else is retained, with flags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from .validation import longest_identical_run


def channel_qc(raw_uv: np.ndarray, cond_uv: np.ndarray, fs: int, names: list[str], cfg: dict) -> pd.DataFrame:
    rq = cfg["recording_qc"]
    rows = []
    for i, ch in enumerate(names):
        x, y = raw_uv[i], cond_uv[i]
        f, p = signal.welch(x, fs=fs, nperseg=fs * 4)
        def bp(lo, hi):
            m = (f >= lo) & (f <= hi)
            return float(np.trapezoid(p[m], f[m]))
        line = bp(*rq["line_noise_band_hz"])
        ref_lo, ref_hi = rq["line_noise_reference_hz"]
        ref = (bp(ref_lo, rq["line_noise_band_hz"][0]) + bp(rq["line_noise_band_hz"][1], ref_hi))
        ref_density = ref / ((rq["line_noise_band_hz"][0] - ref_lo) + (ref_hi - rq["line_noise_band_hz"][1]))
        line_density = line / (rq["line_noise_band_hz"][1] - rq["line_noise_band_hz"][0])
        fc, pc = signal.welch(y, fs=fs, nperseg=fs * 4)
        def bpc(lo, hi):
            m = (fc >= lo) & (fc <= hi)
            return float(np.trapezoid(pc[m], fc[m]))
        total = bpc(0.5, 45)
        rows.append({
            "channel": ch,
            "raw_mean_uv": float(np.mean(x)), "raw_sd_uv": float(np.std(x)),
            "raw_max_abs_uv": float(np.max(np.abs(x))),
            "raw_n_nonfinite": int((~np.isfinite(x)).sum()),
            "raw_longest_identical_run": longest_identical_run(x),
            "line_noise_ratio_db": float(10 * np.log10(line_density / ref_density)) if ref_density > 0 else np.nan,
            "cond_sd_uv": float(np.std(y)),
            "cond_robust_sd_uv": float(1.4826 * np.median(np.abs(y - np.median(y)))),
            "cond_max_abs_uv": float(np.max(np.abs(y))),
            "cond_pct_abs_gt_100uv": float(100 * np.mean(np.abs(y) > 100)),
            "share_delta": bpc(0.5, 4) / total, "share_theta": bpc(4, 8) / total,
            "share_alpha": bpc(8, 13) / total, "share_beta": bpc(13, 30) / total,
            "share_gamma": bpc(30, 45) / total,
            "flat": bool(np.std(x) < cfg["window_qc"]["flat_sd_uv"]),
        })
    return pd.DataFrame(rows)


def window_flags(windows_500: np.ndarray, cfg: dict) -> pd.DataFrame:
    """windows x channels x samples (Track A, conditioned, 500 Hz, before detrend)."""
    q = cfg["window_qc"]
    ptp = np.ptp(windows_500, axis=-1)
    sd = np.std(windows_500, axis=-1)
    runs = np.array([[longest_identical_run(windows_500[i, c]) for c in range(windows_500.shape[1])]
                     for i in range(windows_500.shape[0])])
    high = ptp > q["ptp_uv"]
    flat = sd < q["flat_sd_uv"]
    ident = runs >= q["identical_run_samples"]
    out = pd.DataFrame({
        "window": np.arange(len(ptp)),
        "ptp_fp1_uv": ptp[:, 0], "ptp_fp2_uv": ptp[:, 1],
        "flag_high_amplitude": high.any(axis=1),
        "flag_flat": flat.any(axis=1),
        "flag_identical_run": ident.any(axis=1),
    })
    out["flagged"] = out[["flag_high_amplitude", "flag_flat", "flag_identical_run"]].any(axis=1)
    return out


def recording_decision(chq: pd.DataFrame, wflags: pd.DataFrame, cfg: dict) -> tuple[str, str]:
    rq = cfg["recording_qc"]
    if rq["exclude_if_flat"] and chq["flat"].any():
        return "exclude", "Fp1 or Fp2 flat over the recording"
    frac = float(wflags["flagged"].mean()) if len(wflags) else 0.0
    if frac > rq["exclude_if_flagged_window_frac"]:
        return "exclude", f"{frac:.0%} of analysis windows flagged (limit {rq['exclude_if_flagged_window_frac']:.0%})"
    if frac > 0:
        return "retain_with_window_flags", f"{frac:.1%} of analysis windows flagged; flags carried to all rates"
    return "retain", "no frontal issue found"
