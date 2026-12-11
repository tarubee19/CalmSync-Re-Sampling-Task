"""Paired 160 Hz vs 320 Hz comparison: window-level and recording-level metrics, classification.

Unit of analysis for classification is the recording mean (one eyes-closed recording per
participant), as in Experiment 1. Window-level statistics are reported separately and are
descriptive only because windows within a recording overlap and are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from calmsync_sr import agreement as ag
from calmsync_sr import features as cs

KEYS = ["subject", "window", "start_s"]


def pair_windows(wf: pd.DataFrame, fs0: int = 160, fs1: int = 320) -> pd.DataFrame:
    """Wide table with one row per window and ``<feature>_160`` / ``<feature>_320`` columns.
    Raises if the two rates do not cover identical windows (no silent loss)."""
    a, b = wf[wf.fs == fs0].set_index(KEYS), wf[wf.fs == fs1].set_index(KEYS)
    if not a.index.equals(b.index):
        raise ValueError("160 Hz and 320 Hz windows are not identical in subject/window/start time")
    feats = [n for n in a.columns if n in {f for f, *_ in cs.FEATURES}]
    out = pd.concat([a[feats].add_suffix("_160"), b[feats].add_suffix("_320"),
                     a[["qc_flags"]]], axis=1).reset_index()
    return out


def recording_table(wide: pd.DataFrame, feature: str) -> pd.DataFrame:
    rows = []
    for s, g in wide.groupby("subject"):
        a, b = g[f"{feature}_160"].to_numpy(float), g[f"{feature}_320"].to_numpy(float)
        m = np.isfinite(a) & np.isfinite(b)
        r = ag._corr(a[m], b[m]) if m.sum() >= 3 else np.nan
        rows.append({"participant": s, "ref": a[m].mean() if m.any() else np.nan,
                     "tgt": b[m].mean() if m.any() else np.nan, "r_win": r, "n_windows": int(m.sum())})
    return pd.DataFrame(rows).dropna(subset=["ref", "tgt"]).reset_index(drop=True)


def bland_altman(ref: np.ndarray, tgt: np.ndarray, log_scale: bool) -> dict:
    ref, tgt = np.asarray(ref, float), np.asarray(tgt, float)
    if log_scale:
        ok = (ref > 0) & (tgt > 0)
        a, b = np.log(ref[ok]), np.log(tgt[ok])
    else:
        a, b = ref, tgt
    d = b - a
    sd = d.std(ddof=1)
    return {"scale": "log" if log_scale else "raw", "bias": d.mean(), "sd": sd,
            "loa_low": d.mean() - 1.96 * sd, "loa_high": d.mean() + 1.96 * sd,
            "mean": (a + b) / 2, "diff": d}


def feature_metrics(wide: pd.DataFrame, cfg: dict, bootstrap: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (recording-level metrics + classification, window-level metrics), one row per feature."""
    logf, relf = set(cfg["log_scale_features"]), set(cfg["relative_change_features"])
    crit = cfg["classification"]
    rec_rows, win_rows = [], []
    for f, *_ in cs.FEATURES:
        a_all, b_all = wide[f"{f}_160"].to_numpy(float), wide[f"{f}_320"].to_numpy(float)
        m = np.isfinite(a_all) & np.isfinite(b_all)
        if not m.any():
            continue
        # window level (descriptive; windows overlap)
        pw = ag.paired(a_all, b_all, f in logf, f in relf)
        a, b = a_all[m], b_all[m]
        pct = (b - a) / np.abs(a) * 100 if f in relf and (a > 0).all() else None
        win_rows.append({"feature": f, "n_windows": int(m.sum()),
                         "mae": pw.get("mae_raw"), "bias_raw": pw.get("bias_raw"),
                         "mape_pct": float(np.mean(np.abs(pct))) if pct is not None else np.nan,
                         "mean_pct_change": float(pct.mean()) if pct is not None else np.nan,
                         "median_pct_change": float(np.median(pct)) if pct is not None else np.nan,
                         "pearson": pw.get("pearson_raw"), "spearman": pw.get("spearman"),
                         "ba_bias": pw.get("bias"), "ba_loa_low": pw.get("loa_low"), "ba_loa_high": pw.get("loa_high"),
                         "ba_scale": pw.get("scale")})
        # recording level
        rec = recording_table(wide, f)
        c = ag.criteria(rec, f in logf, f in relf)
        p = c["paired"]
        cls, why = ag.classify(c["r_rec"], c["rho_rec"], c["r_win"], c["std_bias"], c["rel_bias"], crit)
        row = {"feature": f, "n_recordings": p["n"], "mean_160": rec.ref.mean(), "mean_320": rec.tgt.mean(),
               "mae_raw": p.get("mae_raw"), "bias_raw": p.get("bias_raw"),
               "mape_pct": np.nan, "mean_pct_change": np.nan, "median_pct_change": np.nan,
               "rel_change_geo_pct": p.get("rel_change_pct", np.nan),
               "pearson_rec": c["r_rec"], "spearman_rec": c["rho_rec"], "median_r_within_recording": c["r_win"],
               "scale": p.get("scale"), "ba_bias": p.get("bias"), "ba_loa_low": p.get("loa_low"),
               "ba_loa_high": p.get("loa_high"), "std_bias": c["std_bias"], "rel_bias": c["rel_bias"],
               "ccc": p.get("ccc"), "class": cls, "class_reason": why}
        if f in relf and (rec.ref > 0).all():
            pr = (rec.tgt - rec.ref) / rec.ref * 100
            row.update(mape_pct=float(pr.abs().mean()), mean_pct_change=float(pr.mean()),
                       median_pct_change=float(pr.median()))
        if bootstrap:
            ci = ag.bootstrap_criteria(rec, f in logf, f in relf, cfg["bootstrap"]["n"], cfg_seed(cfg), cfg["bootstrap"]["ci"])
            for k, (lo, hi) in ci.items():
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
            row["near_threshold"] = ag.near_threshold({k: ci[k] for k in ci}, crit)
        rec_rows.append(row)
    unavailable = [{"feature": n, "n_recordings": 0, "class": "unavailable",
                    "class_reason": "needs rest recorded after the session; EEGMMIDB has none"}
                   for n in cs.SESSION_LEVEL_UNAVAILABLE]
    rec_df = pd.concat([pd.DataFrame(rec_rows), pd.DataFrame(unavailable)], ignore_index=True)
    return rec_df, pd.DataFrame(win_rows)


def cfg_seed(cfg: dict) -> int:
    return int(cfg["experiment"]["seed"])


def participant_variation(wide: pd.DataFrame, features: list[str], relf: set[str]) -> pd.DataFrame:
    """Per participant: mean paired % change (relative-change features) or mean difference (others)."""
    rows = []
    for s, g in wide.groupby("subject"):
        for f in features:
            a, b = g[f"{f}_160"].to_numpy(float), g[f"{f}_320"].to_numpy(float)
            m = np.isfinite(a) & np.isfinite(b)
            if not m.any():
                continue
            if f in relf and (a[m] > 0).all():
                v, kind = float(np.mean((b[m] - a[m]) / a[m] * 100)), "pct_change"
            else:
                v, kind = float(np.mean(b[m] - a[m])), "abs_difference"
            rows.append({"subject": s, "feature": f, "value": v, "kind": kind})
    return pd.DataFrame(rows)
