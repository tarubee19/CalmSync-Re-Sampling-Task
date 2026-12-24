"""Train (validation only), evaluate on the test participants once at 160 Hz, then the frozen cross-rate test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import models as XM, train as XT
from .common import M6, V6, dg, ev3, f3
from .featlayer import FeatureLayer


def metrics(y, p):
    ok = np.isfinite(p) & np.isfinite(y)
    m = ev3.metrics(y[ok], p[ok])
    return {"windows": int(ok.sum()), "MAE": m["MAE"], "RMSE": m["RMSE"], "Pearson": m["Pearson"], "mean_shift": float(np.mean(p[ok] - y[ok]))}


def check_layer(bundle, cfg, out: Path) -> pd.DataFrame:
    """The torch feature layer against the numpy features of Experiments 3-6 on all validation windows."""
    d = XT.get_data(bundle, cfg, "val")
    got = FeatureLayer(cfg)(torch.from_numpy(d["x"])).numpy(); ref = d["v"].f8
    ok = np.isfinite(ref).all(1)
    rel = np.abs(got[ok] - ref[ok]) / np.maximum(np.abs(ref[ok]), 1e-12)
    t = pd.DataFrame({"feature": f3.NAMES, "max_relative_difference": rel.max(0), "median_relative_difference": np.median(rel, 0)})
    t.to_csv(out / "check_torch_features_vs_numpy_val.csv", index=False, float_format="%.3g")
    # Focus from the torch features with the person's resting baseline = the exact label?
    fr = {p: FeatureLayer(cfg)(torch.from_numpy(w)).numpy() for p, w in d["rest"].items()}
    st = {p: f3.baseline_stats(f[np.isfinite(f).all(1)]) for p, f in fr.items()}
    med = np.stack([st[p][0] for p in d["v"].pid]); mad = np.stack([st[p][1] for p in d["v"].pid])
    pred = f3.focus_score(got, med, mad)
    pd.DataFrame([{"windows": int(ok.sum()), "MAE_exact_torch_layer_vs_label": float(np.nanmean(np.abs(pred - d["v"].y)))}]).to_csv(
        out / "exact_layer_val_mae.csv", index=False, float_format="%.3g")
    return t


def train_all(bundle, cfg, out: Path, log=print) -> pd.DataFrame:
    layer = FeatureLayer(cfg)
    tr, va = XT.get_data(bundle, cfg, "train"), XT.get_data(bundle, cfg, "val")
    rows = []
    for seed in [cfg["seed"], *cfg["extra_seeds"]]:
        d = out / "runs" / f"A_s{seed}"
        if (d / "metrics.json").exists():
            rows.append(json.loads((d / "metrics.json").read_text())); continue
        d.mkdir(parents=True, exist_ok=True)
        net, xf, hist = XT.fit_A(tr, va, cfg, {"seed": seed, "lr": 0.01}, layer, log)
        p = XT.focus_A(net, layer, va["x"], va["rest"], va["v"].pid)[0]
        torch.save({"state": net.state_dict(), "xf": xf.state(), "T": tr["x"].shape[-1]}, d / "checkpoint.pt")
        pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
        m = {"variant": "A_learnable_bands", "seed": seed, **metrics(va["v"].y, p), "edges": net.learned_edges(), "gains": net.log_gain.exp().tolist()}
        (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float)); rows.append(m)
        log(f"A seed {seed}: val MAE {m['MAE']:.3f} edges {m['edges']}")
    for key in cfg["fx"].get("keys", ["spec39"]):
        for lr in cfg["fx"]["lr_grid"]:
            for seed in [cfg["seed"], *cfg["extra_seeds"]]:
                d = out / "runs" / f"D_{key}_lr{lr:g}_s{seed}"
                if (d / "metrics.json").exists():
                    rows.append(json.loads((d / "metrics.json").read_text())); continue
                d.mkdir(parents=True, exist_ok=True)
                net, prep, hist = XT.fit_D(tr, va, cfg, {"seed": seed, "lr": lr}, key, log)
                p = XT.predict_D(net, prep(XT.rest_x(va["v"], key)))
                torch.save({"state": net.state_dict(), "prep": prep.state(), "n_in": len(prep.mu), "key": key}, d / "checkpoint.pt")
                pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
                m = {"variant": f"D_restdiff_{key}", "lr": lr, "seed": seed, **metrics(va["v"].y, p)}
                (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float)); rows.append(m)
                log(f"D {key} lr {lr:g} seed {seed}: val MAE {m['MAE']:.3f}")
    df = pd.DataFrame(rows); df.to_csv(out / "validation_all_runs.csv", index=False, float_format="%.5g")
    return df


def load_A(d: Path, cfg):
    ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
    net = XM.LearnableBands(M6.FeatXform.from_state(ck["xf"]), T=ck["T"]); net.load_state_dict(ck["state"]); net.eval()
    return net


def load_D(d: Path, cfg):
    ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
    net = XM.RestDiff(ck["n_in"], tuple(cfg["fx"].get("hidden", [128, 64])), cfg["fx"].get("dropout", 0.1)); net.load_state_dict(ck["state"]); net.eval()
    return net, M6.S.Prep.from_state(ck["prep"]), ck["key"]


def best_D(df, cfg):
    a = df[df.variant.str.startswith("D_")]
    g = a.groupby(["variant", "lr"]).MAE.mean().sort_values()
    return g.index[0]


def models(out: Path, df, cfg) -> dict:
    """Selected models: A (all seeds) and D (best key and lr by mean validation MAE, all seeds, averaged)."""
    var, lr = best_D(df, cfg)
    seeds = [cfg["seed"], *cfg["extra_seeds"]]
    key = var.split("_", 2)[2]
    return {"A": [load_A(out / "runs" / f"A_s{s}", cfg) for s in seeds],
            "D": [load_D(out / "runs" / f"D_{key}_lr{lr:g}_s{s}", cfg) for s in seeds], "D_name": f"{var} lr {lr:g}"}


def predict(ms: dict, layer, view, x, rest) -> dict:
    res = {"exact_formula_no_model": view.exact()}
    pa = [XT.focus_A(n, layer, x, rest, view.pid)[0] for n in ms["A"]]
    res["A_learnable_bands (mean of 3 seeds)"] = np.mean(pa, 0)
    res["A_learnable_bands (seed 1)"] = pa[0]
    pd_ = [XT.predict_D(n, p(XT.rest_x(view, k))) for n, p, k in ms["D"]]
    res["D_restdiff (mean of 3 seeds)"] = np.mean(pd_, 0)
    res["D_restdiff (seed 1)"] = pd_[0]
    return res


def final160(bundle, cfg, out: Path, df) -> pd.DataFrame:
    ms, layer = models(out, df, cfg), FeatureLayer(cfg)
    d = XT.get_data(bundle, cfg, "test", True)
    v = d["v"]; rows, pred = [], v.meta[["participant", "window_id", "focus"]].copy().reset_index(drop=True)
    for k, p in predict(ms, layer, v, d["x"], d["rest"]).items():
        pred[k] = p
        q = pd.DataFrame({"p": v.pid, "e": np.abs(p - v.y)}).groupby("p").e.mean()
        rows.append({"model": k, **metrics(v.y, p), "participant_MAE_mean": float(q.mean()), "participant_MAE_max": float(q.max())})
    pred.to_csv(out / "predictions_test_160hz.csv.gz", index=False, float_format="%.6g")
    t = pd.DataFrame(rows); t.to_csv(out / "test_160hz_metrics.csv", index=False, float_format="%.5g"); return t


def crossrate(bundle, cfg, out: Path, df, rates=(100, 80, 320), method="fft", log=print) -> pd.DataFrame:
    """Device rate = the 160 Hz windows (and the person's resting windows) resampled with ``method``; then resampled back to 160 Hz
    (the 'to160' path that was best in Experiment 6) and given to the frozen models."""
    ms, layer = models(out, df, cfg), FeatureLayer(cfg)
    rows = []
    for split in ("val", "test"):
        allow = split == "test"
        idx = dg._sample(bundle.meta(split), cfg["fx"].get("windows_per_participant", 60), cfg["seed"])
        meta = bundle.meta(split).loc[idx].reset_index(drop=True)
        x160 = bundle.windows(split, 160, allow)[idx].astype(np.float64)
        rest160 = {p: w.astype(np.float64) for p, w in bundle.baseline(split, 160, allow).items() if p in set(meta.participant)}
        for fs in (160, *rates):
            cond = (lambda a: a.astype(np.float32)) if fs == 160 else (lambda a: V6.resample_any(V6.resample_any(a, 160, fs, method, cfg), fs, 160, method, cfg).astype(np.float32))
            v = V6.condition(bundle, split, idx, fs, method, "to160", cfg, XT.FMAX, allow)
            for k, p in predict(ms, layer, v, cond(x160), {q: cond(w) for q, w in rest160.items()}).items():
                rows.append({"split": split, "model": k, "rate": fs, "method": method if fs != 160 else "-", **metrics(v.y, p)})
        log(f"cross-rate {split} done")
    t = pd.DataFrame(rows); t.to_csv(out / "crossrate_all.csv", index=False, float_format="%.5g"); return t
