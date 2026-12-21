"""Steps 1-2: how much do the Focus features change when the same EEG window is given at another sampling rate,
and which way of resampling disturbs them least? Signal-only: no model, no test-set labels or predictions.

For each validation window the eight Focus features are recomputed at 100, 80 and 320 Hz and compared with the stored
160 Hz features. The Focus formula (Experiment 3, unchanged) is then applied to the recomputed features with the
participant's own 160 Hz baseline, giving the Focus change that resampling alone causes before any model is involved.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sg
from scipy.stats import spearmanr

from .common import Bundle, d3, f3

RATES_ALT = [100, 80, 320]


def resample_window(x: np.ndarray, fs: int, method: str, cfg: dict) -> np.ndarray:
    """x: 2 x 640 (160 Hz, already conditioned and detrended). Returns the same 4 s at ``fs``."""
    native = cfg["dataset"]["native_fs"]
    if method == "exp3_default":
        return d3.to_rate(x, fs, cfg)
    fr = Fraction(fs, native)
    up, down = fr.numerator, fr.denominator
    if method == "polyphase_kaiser":
        return sg.resample_poly(x, up, down, axis=-1)
    if method == "fft":
        return sg.resample(x, int(round(x.shape[-1] * fs / native)), axis=-1)
    if method == "sharp_polyphase":                      # long Kaiser FIR, cut-off at 95 % of the lower Nyquist
        n = max(up, down)
        h = sg.firwin(20 * n + 1, 0.95 / n, window=("kaiser", 9.0))
        return sg.resample_poly(x, up, down, window=h, axis=-1)
    raise ValueError(method)


def features_at(w: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    """The eight Focus inputs for one detrended window at sampling rate fs (same code as Experiment 3, rate made explicit)."""
    from .common import f3 as focus
    cs = d3.cs
    lc = {"bands_hz": cfg["bands_hz"], "spectrum": cfg["spectrum"], "wavelet": cfg["wavelet"], "corrected": cfg["corrected"],
          "tracks": {"A": {"total_hz": cfg["total_hz"], "spectral_entropy_hz": cfg["total_hz"]}}}
    avail = {n: "ok" for n, *_ in cs.FEATURES}
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = cs.window_features(w, fs, "A", lc, avail)
    except ZeroDivisionError:
        return np.full(len(focus.NAMES), np.nan)
    v["spectral_entropy"], v["wavelet_entropy"] = v["spectral_entropy_avg"], v["wavelet_entropy_fp1"]
    out = np.array([v[n] for n in focus.NAMES], float)
    if min(v["alpha"], v["beta"], v["theta"]) <= 1e-12:
        out[:] = np.nan
    return out


def _sample(meta: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in meta.groupby("participant"):
        ii = g.index.to_numpy()
        idx.extend(rng.choice(ii, min(n, len(ii)), replace=False))
    return np.array(sorted(idx))


def run(bundle: Bundle, cfg: dict, out: Path) -> dict:
    dg = cfg["diagnostics"]
    split = dg["split"]
    meta = bundle.meta(split)
    idx = _sample(meta, dg["windows_per_participant"], cfg["seed"])
    x160 = bundle.windows(split, 160)[idx].astype(float)
    m = meta.loc[idx].reset_index(drop=True)
    base = pd.read_csv(bundle.exp3 / "baseline_statistics.csv").set_index("participant")
    med = base.loc[m.participant, [f"median_{n}" for n in f3.NAMES]].to_numpy(float)
    mad = base.loc[m.participant, [f"mad_{n}" for n in f3.NAMES]].to_numpy(float)
    ref = np.stack([features_at(w, 160, cfg) for w in x160])
    ok = np.isfinite(ref).all(1)
    focus160 = f3.focus_score(ref, med, mad)
    rows, rows_f = [], []
    for method in dg["methods"]:
        for fs in RATES_ALT:
            xr = [resample_window(w, fs, method, cfg) for w in x160]
            feat = np.stack([features_at(w, fs, cfg) for w in xr])
            good = ok & np.isfinite(feat).all(1)
            for j, name in enumerate(f3.NAMES):
                a, b = ref[good, j], feat[good, j]
                rows.append({"method": method, "rate": fs, "feature": name,
                             "median_rel_change_pct": 100 * float(np.median(np.abs(b - a) / (np.abs(a) + 1e-12))),
                             "spearman_vs_160": float(spearmanr(a, b)[0]),
                             "median_signed_rel_change_pct": 100 * float(np.median((b - a) / (np.abs(a) + 1e-12)))})
            fr = f3.focus_score(feat[good], med[good], mad[good])
            d = fr - focus160[good]
            rows_f.append({"method": method, "rate": fs, "windows": int(good.sum()), "MAE_vs_160_focus": float(np.mean(np.abs(d))),
                           "mean_shift": float(np.mean(d)), "p90_abs_change": float(np.quantile(np.abs(d), 0.9)),
                           "pearson_vs_160_focus": float(np.corrcoef(fr, focus160[good])[0, 1])})
    pd.DataFrame(rows).to_csv(out / "feature_change_by_rate.csv", index=False, float_format="%.5g")
    pd.DataFrame(rows_f).to_csv(out / "focus_change_from_resampling.csv", index=False, float_format="%.5g")
    return {"windows": int(ok.sum()), "split": split}
