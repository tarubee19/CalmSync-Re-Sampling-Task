"""Native-rate sweep: the eight Focus features computed AT the new sampling rate with the written definitions, no model.

For each validation window (160 Hz, conditioned and detrended exactly as in Experiments 3 to 5) we make the same 4 s at a lower or higher rate
(two resampling methods), compute the eight features there with the unchanged feature code (Welch with 1 s segments, so 1 Hz bins at
every rate; entropy over the bins that exist up to 45 Hz; Haar wavelet with 4 levels on the native samples), apply the unchanged Focus formula
with the participant's own 160 Hz baseline, and compare with the Focus computed at 160 Hz.

Nothing is trained and no test window is read.  Where a band or the 45 Hz limit lies above the Nyquist frequency of the new rate, the feature
is computed over the bins that exist; the table says which features are cut that way.  The extra column "wavelet entropy held at 160 Hz" is a
diagnostic (which part of the shift comes from that one feature); it is not a model or a changed definition.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import Bundle, dg, f3

# highest frequency (Hz) each feature's definition needs; the wavelet entropy has no fixed range (its levels depend on the rate)
NEEDS_HZ = {"EI": 30, "TBR": 30, "MWI": 45, "alpha": 13, "beta": 30, "theta": 8, "spectral_entropy": 45, "wavelet_entropy": None}


def cut_features(fs: int) -> str:
    nyq = fs / 2
    cut = [n for n in f3.NAMES if NEEDS_HZ[n] is not None and NEEDS_HZ[n] > nyq]
    return ", ".join(cut) if cut else "none"


def _features(w, fs, cfg):
    try:
        return dg.features_at(w, fs, cfg)
    except Exception:                                   # a band with no usable bins at this rate: the window is not usable
        return np.full(len(f3.NAMES), np.nan)


def run(bundle: Bundle, cfg: dict, out: Path, log=print) -> pd.DataFrame:
    c = cfg["fx4"]; split = c["split"]
    out = out / "rates"; out.mkdir(exist_ok=True, parents=True)
    meta = bundle.meta(split)
    idx = dg._sample(meta, c["windows_per_participant"], cfg["seed"])
    x160 = bundle.windows(split, 160)[idx].astype(float)
    m = meta.loc[idx].reset_index(drop=True)
    base = pd.read_csv(bundle.exp3 / "baseline_statistics.csv").set_index("participant")
    med = base.loc[m.participant, [f"median_{n}" for n in f3.NAMES]].to_numpy(float)
    mad = base.loc[m.participant, [f"mad_{n}" for n in f3.NAMES]].to_numpy(float)
    ref = np.stack([_features(w, 160, cfg) for w in x160])
    ok = np.isfinite(ref).all(1)
    focus160 = f3.focus_score(ref, med, mad)
    jw = f3.NAMES.index("wavelet_entropy")
    rows_f, rows = [], []
    for method in c["methods"]:
        for fs in c["rates"]:
            if method == "exp3_default" and fs > 160 and fs % 160:
                continue                                   # that resampler upsamples by whole factors only
            xr = [dg.resample_window(w, fs, method, cfg) for w in x160]
            feat = np.stack([_features(w, fs, cfg) for w in xr])
            good = ok & np.isfinite(feat).all(1)
            if good.sum() < c.get("min_windows", 20):
                log(f"{method} {fs} Hz: only {int(good.sum())} usable windows, skipped"); continue
            for j, name in enumerate(f3.NAMES):
                a, b = ref[good, j], feat[good, j]
                rows.append({"method": method, "rate": fs, "feature": name,
                             "median_rel_change_pct": 100 * float(np.median(np.abs(b - a) / (np.abs(a) + 1e-12))),
                             "median_signed_rel_change_pct": 100 * float(np.median((b - a) / (np.abs(a) + 1e-12))),
                             "spearman_vs_160": float(spearmanr(a, b)[0])})
            fr = f3.focus_score(feat[good], med[good], mad[good])
            held = feat[good].copy(); held[:, jw] = ref[good, jw]
            fh = f3.focus_score(held, med[good], mad[good])
            d = fr - focus160[good]
            rows_f.append({"method": method, "rate": fs, "nyquist_hz": fs / 2, "features_cut_by_nyquist": cut_features(fs),
                           "windows": int(good.sum()), "windows_not_usable": int((~good).sum()),
                           "MAE_vs_160_focus": float(np.mean(np.abs(d))), "mean_shift": float(np.mean(d)),
                           "p90_abs_change": float(np.quantile(np.abs(d), 0.9)), "pearson_vs_160_focus": float(np.corrcoef(fr, focus160[good])[0, 1]),
                           "MAE_wavelet_entropy_held_at_160": float(np.mean(np.abs(fh - focus160[good])))})
            log(f"{method} {fs} Hz: Focus MAE {rows_f[-1]['MAE_vs_160_focus']:.2f}  (wavelet entropy held: {rows_f[-1]['MAE_wavelet_entropy_held_at_160']:.2f})  windows {int(good.sum())}")
    fc = pd.DataFrame(rows); fo = pd.DataFrame(rows_f)
    fc.to_csv(out / "native_feature_change.csv", index=False, float_format="%.5g")
    fo.to_csv(out / "native_focus_change.csv", index=False, float_format="%.5g")
    return fo


def summarize(out: Path) -> str:
    d = out / "rates"
    fo = pd.read_csv(d / "native_focus_change.csv"); fc = pd.read_csv(d / "native_feature_change.csv")
    s = fo.sort_values(["method", "rate"])[["method", "rate", "features_cut_by_nyquist", "windows", "MAE_vs_160_focus", "mean_shift", "MAE_wavelet_entropy_held_at_160"]].round(2)
    p = fc[fc.method == fc.method.iloc[0]].pivot_table(index="feature", columns="rate", values="median_rel_change_pct").round(3)
    return s.to_string(index=False) + "\n\nmedian relative change of each feature (%), method " + fc.method.iloc[0] + "\n" + p.to_string()
