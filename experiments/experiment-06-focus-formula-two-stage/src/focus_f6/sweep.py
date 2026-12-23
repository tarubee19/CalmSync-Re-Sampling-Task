"""Down to which sampling rate are the Focus features (and the frozen models) preserved?  Validation participants only.

For each device rate, method and path the eight features are recomputed and compared with the 160 Hz values of the same windows.
Path ``native``: features at the device rate. Path ``to160``: downsample, then upsample back to 160 Hz, then the 160 Hz pipeline.
``sweep_summary.csv`` gives, per feature, the lowest rate down to which the median relative change stays below each tolerance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import train as T, xrate
from .common import Bundle, dg, f3
from .views import PATHS, condition


def run(bundle: Bundle, cfg, out: Path, log=print) -> pd.DataFrame:
    sw = cfg["sweep"]
    fm = T.fmaxes(cfg)
    sel_f = out / "selection.json"
    models = xrate.load_models(out, cfg, json.loads(sel_f.read_text())) if sel_f.exists() else {}
    idx = dg._sample(bundle.meta("val"), sw["windows_per_participant"], cfg["seed"])
    v160 = condition(bundle, "val", idx, 160, "exp3_default", "native", cfg, fm)
    ref_models = xrate.predict_all(models, v160) if models else {"formula_exact_no_model": v160.exact()}
    rows = []
    for method in sw["methods"]:
        for fs in sw["rates"]:
            for path in PATHS:
                fmx = {k: m for k, m in fm.items() if path == "to160" or fs / 2 > m}     # a spectrum up to m Hz needs Nyquist above m
                v = condition(bundle, "val", idx, fs, method, path, cfg, fmx)
                ok = np.isfinite(v160.f8).all(1) & np.isfinite(v.f8).all(1)
                for j, name in enumerate(f3.NAMES):
                    a, b = v160.f8[ok, j], v.f8[ok, j]
                    rows.append({"kind": "feature", "method": method, "rate": fs, "path": path, "name": name,
                                 "median_rel_change_pct": 100 * float(np.median(np.abs(b - a) / (np.abs(a) + 1e-12))),
                                 "spearman_vs_160": float(spearmanr(a, b)[0])})
                use = {n: m for n, m in models.items() if n in T.FORMULA or T.KEYS[n][0] in v.sp}
                preds = xrate.predict_all(use, v) if use else {"formula_exact_no_model": v.exact()}
                for k, p in preds.items():
                    rows.append({"kind": "model", "method": method, "rate": fs, "path": path, "name": k, **xrate._metrics(v.y, p),
                                 "MAE_vs_160_prediction": float(np.nanmean(np.abs(p - ref_models[k])))})
                log(f"sweep {method} {fs} Hz {path} done")
    t = pd.DataFrame(rows)
    t.to_csv(out / "sweep_all.csv", index=False, float_format="%.5g")
    return summarise(t, sw, out)


def summarise(t: pd.DataFrame, sw: dict, out: Path) -> pd.DataFrame:
    f = t[t.kind == "feature"]
    rows = []
    for (method, path, name), g in f.groupby(["method", "path", "name"]):
        g = g.sort_values("rate", ascending=False)
        r = {"method": method, "path": path, "feature": name}
        for tol in sw["tolerances_pct"]:
            ok = (g.median_rel_change_pct <= tol).to_numpy()
            keep = np.cumprod(ok)                                   # still preserved at every higher rate too
            r[f"lowest_rate_within_{tol}pct"] = int(g.rate.to_numpy()[keep.astype(bool)].min()) if keep.any() else None
        r["change_pct_at_100"] = float(g.loc[g.rate == 100, "median_rel_change_pct"].iloc[0]) if (g.rate == 100).any() else None
        r["change_pct_at_80"] = float(g.loc[g.rate == 80, "median_rel_change_pct"].iloc[0]) if (g.rate == 80).any() else None
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(out / "sweep_summary.csv", index=False)
    return s
