"""160 Hz test evaluation (once) and the frozen cross-rate evaluation.

Every model is trained at 160 Hz only. At each device rate (100, 80, 320 Hz) x resampling method x path (native / to160), the same frozen
checkpoint is applied to windows (and resting windows) that were resampled, and compared with the unchanged 160 Hz Focus labels.
``attribution`` shows which Focus feature causes the change: all eight features at 160 Hz except one taken from the device rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M, train as T
from .common import Bundle, dg, ev3, f3
from .views import PATHS, condition, full160


def _metrics(y, p):
    ok = np.isfinite(p) & np.isfinite(y)
    m = ev3.metrics(y[ok], p[ok])
    return {"windows": int(ok.sum()), "MAE": m["MAE"], "RMSE": m["RMSE"], "Pearson": m["Pearson"], "mean_shift": float(np.mean(p[ok] - y[ok]))}


def load_models(out: Path, cfg, sel: dict) -> dict:
    return {v["variant"]: T.load_net(out / "runs" / v["primary_id"] / "checkpoint.pt", cfg)[:2] + (v,) for v in sel["variants"]}


def predict_all(models: dict, view) -> dict:
    res = {"formula_exact_no_model": view.exact()}
    z = None
    for name, (net, prep, v) in models.items():
        if name in T.FORMULA:
            z = view.z8() if z is None else z
            ok = np.isfinite(z).all(1)
            p = np.full(len(z), np.nan); p[ok] = M.predict_formula(net, z[ok])
        else:
            p = M.two_stage_focus(net, prep, view, T.KEYS[name][0])[0]
        res[name] = p
    return res


def final160(bundle: Bundle, cfg, out: Path, sel: dict) -> pd.DataFrame:
    """Frozen primary checkpoints, once, on all windows of the 9 test participants at 160 Hz."""
    models = load_models(out, cfg, sel)
    v = full160(bundle, "test", cfg, T.fmaxes(cfg), allow_test=True)
    preds = predict_all(models, v)
    pred = v.meta[["participant", "recording", "window_id", "start_s", "focus"]].copy().reset_index(drop=True)
    rows = []
    for k, p in preds.items():
        pred[k] = p
        q = pd.DataFrame({"p": v.pid, "e": np.abs(p - v.y)}).groupby("p").e.mean()
        rows.append({"model": k, **_metrics(v.y, p), "participant_MAE_mean": float(q.mean()), "participant_MAE_max": float(q.max())})
    pred.to_csv(out / "predictions_test_160hz.csv.gz", index=False, float_format="%.6g")
    t = pd.DataFrame(rows)
    t.to_csv(out / "test_160hz_metrics.csv", index=False, float_format="%.6g")
    return t


def crossrate(bundle: Bundle, cfg, out: Path, sel: dict, log=print) -> pd.DataFrame:
    f6 = cfg["f6"]
    models = load_models(out, cfg, sel)
    fm = T.fmaxes(cfg)
    rows, attr = [], []
    for split in ("val", "test"):
        allow = split == "test"
        idx = dg._sample(bundle.meta(split), f6["windows_per_participant"], cfg["seed"])
        v160 = condition(bundle, split, idx, 160, "exp3_default", "native", cfg, fm, allow)
        for k, p in predict_all(models, v160).items():
            rows.append({"split": split, "model": k, "rate": 160, "method": "-", "path": "-", **_metrics(v160.y, p)})
        z160 = v160.z8()
        for method in f6["methods"]:
            for fs in f6["rates"]:
                for path in PATHS:
                    vv = condition(bundle, split, idx, fs, method, path, cfg, fm, allow)
                    for k, p in predict_all(models, vv).items():
                        rows.append({"split": split, "model": k, "rate": fs, "method": method, "path": path, **_metrics(vv.y, p)})
                    if split == "val" and path == "native":                     # which feature causes the shift
                        zf = vv.z8()
                        for j, name in enumerate(["none (all at 160 Hz)"] + f3.NAMES + ["all eight"]):
                            zm = z160.copy()
                            if j == len(f3.NAMES) + 1:
                                zm = zf
                            elif j > 0:
                                zm[:, j - 1] = zf[:, j - 1]
                            p = M.focus_from_z(zm)
                            ok = np.isfinite(p)
                            attr.append({"method": method, "rate": fs, "feature_changed": name, "windows": int(ok.sum()),
                                         "MAE_vs_label": float(np.mean(np.abs(p[ok] - vv.y[ok]))), "mean_shift": float(np.mean(p[ok] - vv.y[ok]))})
                    log(f"{split} {method} {fs} Hz {path} done")
    t = pd.DataFrame(rows)
    t.to_csv(out / "crossrate_all.csv", index=False, float_format="%.6g")
    pd.DataFrame(attr).to_csv(out / "attribution_by_feature.csv", index=False, float_format="%.6g")
    return t


def best_methods(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Resampling method and path chosen on VALIDATION (mean MAE over the three device rates), per model; the test MAE of that choice is reported."""
    v = t[(t.split == "val") & (t.rate != 160)].groupby(["model", "method", "path"]).MAE.mean().reset_index()
    best = v.loc[v.groupby("model").MAE.idxmin()].rename(columns={"MAE": "val_MAE_mean_3_rates"})
    te = t[(t.split == "test") & (t.rate != 160)].merge(best[["model", "method", "path"]], on=["model", "method", "path"])
    wide = te.pivot_table(index="model", columns="rate", values="MAE").add_prefix("test_MAE_").reset_index()
    wide["test_MAE_mean_3_rates"] = wide[[c for c in wide.columns if c.startswith("test_MAE_") and c != "test_MAE_mean_3_rates"]].mean(axis=1)
    r = best.merge(wide, on="model")
    r.to_csv(out / "best_method_by_validation.csv", index=False, float_format="%.6g")
    return r
