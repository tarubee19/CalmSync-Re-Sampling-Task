"""Part B (160 Hz only): which input features give the lowest Focus error, and which information matters?

Everything here is trained and evaluated at 160 Hz. Every input is calibrated with the participant's own resting windows
(the same 160 Hz R01 windows as before). Variants fall in four groups:
  feature  : what the model is shown (spectrum bins, band powers, + entropies, spectrum + all, formula's own eight features)
  reduce   : ways of compressing the spectrum (PCA = max variance, PLS = directions that predict Focus, top-k by correlation)
  ablation : the full spectrum with one piece of information removed (to see what the error depends on)
``formula8`` is the formula's own eight robust-z inputs. Focus is an exact function of them, so it is an upper bound
(the model learns the formula), not a result, and it is never a candidate for selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from . import spectral as S
from .common import Bundle, d3, ev3, f3

# (name, kind, reducer, group, test-evaluated, reason)
VARIANTS = [
    ("spectrum", "spectrum", "none", "feature", True, "Reference: log power in 1 Hz bins 1-30 Hz for both channels, plus the same minus the person's resting spectrum"),
    ("bands", "bands", "none", "feature", True, "Focus is built from band powers, so give only delta/theta/alpha/beta/low beta/high beta/gamma power and RMS (8 numbers per window)"),
    ("bands_entropy", "bands_entropy", "none", "feature", True, "Band powers plus the two entropy measures the formula also uses (spectral and wavelet entropy)"),
    ("spectrum_all", "spectrum_all", "none", "feature", True, "Everything: spectrum bins, band powers and entropies"),
    ("formula8_upper_bound", "formula8", "none", "upper_bound", True, "The formula's own eight robust-z inputs. Focus is an exact function of these, so this is an upper bound, not a result"),
    ("spectrum+pca12", "spectrum", "pca12", "reduce", True, "PCA, 12 components: keeps directions of largest variance (not necessarily those that matter for Focus)"),
    ("spectrum+pca24", "spectrum", "pca24", "reduce", True, "PCA, 24 components: tests whether more components recover what 12 lose"),
    ("spectrum+pca40", "spectrum", "pca40", "reduce", True, "PCA, 40 components"),
    ("spectrum+pls8", "spectrum", "pls8", "reduce", True, "Partial least squares, 8 components: directions chosen to predict Focus on the training data, not just to have large variance"),
    ("spectrum+pls16", "spectrum", "pls16", "reduce", True, "Partial least squares, 16 components"),
    ("spectrum+sel20", "spectrum", "sel20", "reduce", True, "Keep the 20 inputs most correlated with Focus on the training data"),
    ("spectrum+sel40", "spectrum", "sel40", "reduce", True, "Keep the 40 inputs most correlated with Focus on the training data"),
    ("abl_no_calibration", "spec_nocal", "none", "ablation", False, "Remove the resting-spectrum subtraction (spectrum only): how much does calibration matter?"),
    ("abl_calibration_only", "spec_cal_only", "none", "ablation", False, "Keep only the difference from the resting spectrum"),
    ("abl_fp1_only", "spec_fp1", "none", "ablation", False, "Fp1 channel only"),
    ("abl_fp2_only", "spec_fp2", "none", "ablation", False, "Fp2 channel only"),
    ("abl_below_20hz", "spec_le20", "none", "ablation", False, "Remove 21-30 Hz (high beta)"),
    ("abl_no_delta", "spec_no_delta", "none", "ablation", False, "Remove 1-3 Hz (delta)"),
]
INFO = {v[0]: v for v in VARIANTS}
EXTRA = ["rel_delta", "rel_theta", "rel_alpha_avg", "theta_alpha", "low_high_beta", "high_beta_share", "FAA",
         "kurtosis_avg", "hjorth_complexity_avg", "coh_theta", "coh_alpha", "coh_beta", "theta_c", "beta_c"]   # not Focus-formula inputs
FEAT_COLS = 18 + len(EXTRA)   # 0-7 log10 band powers + RMS, 8-9 entropies, 10-17 the formula's eight raw features (f3.NAMES order), 18+ EXTRA


# ---------------------------------------------------------------- features
def _lc(cfg: dict) -> dict:
    return {"bands_hz": cfg["bands_hz"], "spectrum": cfg["spectrum"], "wavelet": cfg["wavelet"], "corrected": cfg["corrected"],
            "tracks": {"A": {"total_hz": cfg["total_hz"], "spectral_entropy_hz": cfg["total_hz"]}}}


def _vec(w: np.ndarray, cfg: dict) -> np.ndarray:
    cs = d3.cs
    avail = {n: "ok" for n, *_ in cs.FEATURES}
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = cs.window_features(w, cfg["dataset"]["native_fs"], "A", _lc(cfg), avail)
    except ZeroDivisionError:
        return np.full(FEAT_COLS, np.nan)
    v["spectral_entropy"], v["wavelet_entropy"] = v["spectral_entropy_avg"], v["wavelet_entropy_fp1"]
    bands = [np.log10(max(v[k], 1e-12)) for k in ("delta", "theta", "alpha", "beta", "low_beta", "high_beta", "gamma", "rms_avg")]
    return np.array(bands + [v["spectral_entropy_avg"], v["wavelet_entropy_fp1"]] + [v[n] for n in f3.NAMES] + [v[n] for n in EXTRA], float)


def _chunk(x: np.ndarray, cfg: dict) -> np.ndarray:
    return np.stack([_vec(w.astype(float), cfg) for w in x])


def window_features(x: np.ndarray, cfg: dict) -> np.ndarray:
    parts = np.array_split(x, max(1, min(16, len(x) // 200 + 1)))
    return np.concatenate(Parallel(n_jobs=-1)(delayed(_chunk)(p, cfg) for p in parts))


def feats(bundle: Bundle, split: str, cfg: dict, allow_test: bool = False):
    """(task features N x 18, {participant: baseline features n x 18}); cached next to the windows."""
    f = bundle.work / f"ladder_feats2_{split}.npz"
    if f.exists():
        z = np.load(f)
        return z["task"], {k[5:]: z[k] for k in z.files if k.startswith("base_")}
    task = window_features(bundle.windows(split, 160, allow_test), cfg)
    base = {p: window_features(w, cfg) for p, w in bundle.baseline(split, 160, allow_test).items()}
    assert np.isfinite(task).all() and all(np.isfinite(b).all() for b in base.values()), "non-finite features"
    np.savez(f, task=task, **{f"base_{p}": b for p, b in base.items()})
    return task, base


def _calibrate(task, base, bundle, split, cols, k=None, rz=False):
    pid = bundle.meta(split).participant
    if rz:      # the formula's own style of baseline: (x - median) / (1.4826 * MAD) of the person's resting windows, clipped at +-5
        st = {p: (np.median(b[:k][:, cols], 0), np.median(np.abs(b[:k][:, cols] - np.median(b[:k][:, cols], 0)), 0)) for p, b in base.items()}
        med = np.stack([st[p][0] for p in pid]); mad = np.stack([st[p][1] for p in pid])
        return np.concatenate([f3.robust_z(task[:, cols], med, mad), task[:, cols]], 1)
    mean_b = {p: b[:k][:, cols].mean(0) for p, b in base.items()}      # k = use only the first k resting windows (short calibration)
    ref = np.stack([mean_b[p] for p in pid])
    return np.concatenate([task[:, cols] - ref, task[:, cols]], 1)


def raw_inputs(bundle: Bundle, split: str, cfg: dict, kind: str, allow_test: bool = False) -> np.ndarray:
    """Calibrated, unscaled model inputs for the 160 Hz task windows of a split.
    ``kind`` may end in ``@k`` (e.g. ``bands_entropy@15``): calibrate with only the first k resting windows."""
    k, rz = None, False
    if "@" in kind:
        kind, ks = kind.split("@"); k = int(ks)
    if kind.endswith("_rz"):
        kind, rz = kind[:-3], True
    if kind == "formula8":
        task, base = feats(bundle, split, cfg, allow_test)
        pid = bundle.meta(split).participant.to_numpy()
        stats = {p: f3.baseline_stats(b[:, 10:18]) for p, b in base.items()}
        med = np.stack([stats[p][0] for p in pid]); mad = np.stack([stats[p][1] for p in pid])
        return f3.robust_z(task[:, 10:18], med, mad).astype(np.float32)
    if kind in ("bands", "bands_entropy", "bands_ext", "spectrum_all"):
        task, base = feats(bundle, split, cfg, allow_test)
        cols = list(range(8)) if kind == "bands" else list(range(10)) if kind in ("bands_entropy", "spectrum_all") else list(range(10)) + list(range(18, FEAT_COLS))
        x = _calibrate(task, base, bundle, split, cols, k, rz)
        if kind == "spectrum_all":
            x = np.concatenate([_spec(bundle, split, cfg, allow_test, k, rz), x], 1)
        return x.astype(np.float32)
    x = _spec(bundle, split, cfg, allow_test, k, rz)
    if kind == "spectrum":
        return x
    nb = cfg["spec"]["fmax_hz"] - cfg["spec"]["fmin_hz"] + 1
    i = np.arange(x.shape[1]); blk, ch, fr = i // (2 * nb), (i % (2 * nb)) // nb, cfg["spec"]["fmin_hz"] + i % nb   # blk 0 = difference, 1 = spectrum
    keep = {"spec_nocal": blk == 1, "spec_cal_only": blk == 0, "spec_fp1": ch == 0, "spec_fp2": ch == 1,
            "spec_le20": fr <= 20, "spec_no_delta": fr >= 4}[kind]
    return x[:, keep]


def _spec(bundle, split, cfg, allow_test, k, rz=False):
    sp = cfg["spec"]
    if k is None and not rz:
        return S.calibrated(bundle, split, 160, cfg, allow_test)
    s = S.log_spectrum(bundle.windows(split, 160, allow_test), 160, sp["fmin_hz"], sp["fmax_hz"])
    bl = {p: S.log_spectrum(w[:k], 160, sp["fmin_hz"], sp["fmax_hz"]) for p, w in bundle.baseline(split, 160, allow_test).items()}
    pid = bundle.meta(split).participant
    mu = np.stack([bl[p].mean(0) for p in pid])
    if rz:      # per-bin z-score against the person's own resting spectrum (mean and spread over resting windows)
        sd = np.maximum(np.stack([bl[p].std(0) for p in pid]), 0.02)
        d = np.clip((s - mu) / sd, -5, 5)
    else:
        d = s - mu
    return np.concatenate([d.reshape(len(s), -1), s.reshape(len(s), -1)], 1)


# ---------------------------------------------------------------- reducers
class LPrep:
    """Standardise on the training inputs, then optionally reduce (PCA / PLS / top-k by correlation)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, reducer: str):
        self.mu, self.sd = x.mean(0), np.maximum(x.std(0), 1e-6)
        z = (x - self.mu) / self.sd
        self.kind, self.k = ("none", None) if reducer == "none" else (reducer[:3], int(reducer[3:]))
        self.m = self.idx = None
        if self.kind == "pca":
            _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
            self.m = vt[:self.k].T.astype(np.float32)
        elif self.kind == "pls":
            from sklearn.cross_decomposition import PLSRegression
            self.m = PLSRegression(n_components=self.k, scale=False).fit(z, y).x_rotations_.astype(np.float32)
        elif self.kind == "sel":
            c = np.abs([np.corrcoef(z[:, j], y)[0, 1] for j in range(z.shape[1])])
            self.idx = np.sort(np.argsort(-np.nan_to_num(c))[:self.k])

    def __call__(self, x):
        z = ((x - self.mu) / self.sd).astype(np.float32)
        return z @ self.m if self.m is not None else z[:, self.idx] if self.idx is not None else z

    def state(self) -> dict:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "kind": self.kind, "k": self.k,
                "m": None if self.m is None else self.m.tolist(), "idx": None if self.idx is None else self.idx.tolist()}

    @classmethod
    def from_state(cls, s):
        o = cls.__new__(cls)
        o.mu, o.sd, o.kind, o.k = np.asarray(s["mu"]), np.asarray(s["sd"]), s["kind"], s["k"]
        o.m = None if s["m"] is None else np.asarray(s["m"], np.float32)
        o.idx = None if s["idx"] is None else np.asarray(s["idx"])
        return o


# ---------------------------------------------------------------- training
def run_one(spec: dict, bundle: Bundle, cfg: dict, out: Path, cache: dict, log=print) -> dict:
    spec = {**spec}; spec["id"] = rid = f"{spec['variant']}_lr{spec['lr']:g}_s{spec['seed']}"
    d = out / "runs" / rid
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    _, kind, reducer, *_ = INFO[spec["variant"]]
    if ("raw", kind) not in cache:
        cache[("raw", kind)] = (raw_inputs(bundle, "train", cfg, kind), raw_inputs(bundle, "val", cfg, kind))
    xtr, xva = cache[("raw", kind)]
    ytr, yva = bundle.y("train"), bundle.y("val")
    if ("prep", spec["variant"]) not in cache:
        cache[("prep", spec["variant"])] = LPrep(xtr, ytr, reducer)
    prep = cache[("prep", spec["variant"])]
    net, hist, pv = S.fit(spec, prep(xtr), ytr, prep(xva), yva, cfg, log)
    meta = bundle.meta("val")
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    pd.DataFrame({"window_id": meta.window_id, "participant": meta.participant, "focus": yva, "pred": pv}).to_csv(
        d / "val_pred.csv.gz", index=False, float_format="%.6g")
    n_in = int(prep(xva[:1]).shape[1])
    torch.save({"state": net.state_dict(), "spec": spec, "prep": prep.state(), "n_in": n_in, "train_median_focus": float(np.median(ytr))}, d / "checkpoint.pt")
    m = {**ev3.metrics(yva, pv), **spec, "parameters": S.n_params(net), "inputs": n_in, "best_epoch": int(np.argmin([h["val_mae"] for h in hist]) + 1)}
    q = pd.DataFrame({"p": meta.participant, "e": np.abs(pv - yva)}).groupby("p").e.mean()
    m["participant_MAE_mean"], m["participant_MAE_sd"] = float(q.mean()), float(q.std())
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def collect(out: Path) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/metrics.json"))])
    df.to_csv(out / "validation_all_runs.csv", index=False, float_format="%.6g")
    return df


def train_all(bundle, cfg, out, cache, log=print) -> pd.DataFrame:
    for name, *_ in VARIANTS:
        res = [run_one({"variant": name, "lr": lr, "seed": cfg["seed"]}, bundle, cfg, out, cache, log) for lr in cfg["spec"]["lr_grid"]]
        best = min(res, key=lambda r: r["MAE"])
        for s in cfg["extra_seeds"]:
            run_one({"variant": name, "lr": float(best["lr"]), "seed": s}, bundle, cfg, out, cache, log)
    return collect(out)


def select(df: pd.DataFrame, cfg: dict, out: Path) -> dict:
    rows = []
    for name, kind, reducer, group, *_ in VARIANTS:
        a = df[df.variant == name]
        prim = a[a.seed == cfg["seed"]]
        top = prim.loc[prim.MAE.idxmin()]
        runs = a[a.lr == top.lr]
        rows.append({"variant": name, "group": group, "kind": kind, "reducer": reducer, "lr": float(top.lr), "seeds": len(runs), "inputs": int(top.inputs),
                     "parameters": int(top.parameters), "mean_val_MAE": runs.MAE.mean(), "sd_val_MAE": runs.MAE.std(ddof=0),
                     "mean_val_RMSE": runs.RMSE.mean(), "mean_val_Pearson": runs.Pearson.mean(), "mean_val_R2": runs.R2.mean(),
                     "primary_id": top["id"]})
    t = pd.DataFrame(rows)
    cand = t[t.group.isin(["feature", "reduce"])].sort_values("mean_val_MAE")
    res = {"variants": t.to_dict("records"), "selected": cand.iloc[0].to_dict(),
           "rule": "lowest mean validation MAE over 3 seeds among 'feature' and 'reduce' variants; formula8 (upper bound) and ablations are never candidates"}
    (out / "selection.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def final(bundle: Bundle, cfg: dict, out: Path, sel: dict) -> pd.DataFrame:
    """Frozen primary checkpoint of every non-ablation variant, evaluated once on the 9 test participants at 160 Hz."""
    rows, meta = [], bundle.meta("test")
    pred = meta[["participant", "recording", "window_id", "start_s", "focus"]].copy().reset_index(drop=True)
    for v in sel["variants"]:
        if not INFO[v["variant"]][4]:
            continue
        ck = torch.load(out / "runs" / v["primary_id"] / "checkpoint.pt", map_location="cpu", weights_only=False)
        net = S.SpecNet(ck["n_in"], cfg["spec"]["hidden"], cfg["spec"]["dropout"]); net.load_state_dict(ck["state"]); net.eval()
        prep = LPrep.from_state(ck["prep"])
        p = S.predict(net, prep(raw_inputs(bundle, "test", cfg, v["kind"], allow_test=True)))
        pred[v["variant"]] = p
        rows.append({"variant": v["variant"], **ev3.metrics(pred.focus, p),
                     "participant_MAE_mean": float(pd.DataFrame({"p": pred.participant, "e": np.abs(p - pred.focus)}).groupby("p").e.mean().mean())})
    pred["constant_median"] = float(np.median(bundle.y("train")))
    pred.to_csv(out / "predictions_test_160hz.csv.gz", index=False, float_format="%.6g")
    t = pd.DataFrame(rows)
    t.loc[len(t)] = {"variant": "constant_median", **ev3.metrics(pred.focus, pred.constant_median)}
    t.to_csv(out / "test_160hz_metrics.csv", index=False, float_format="%.6g")
    return t


def formula_check(bundle: Bundle, cfg: dict, out: Path) -> dict:
    """Sanity check: the 18-column features, passed through the Focus formula with the participant's resting baseline, should reproduce the labels."""
    task, base = feats(bundle, "val", cfg)
    pid = bundle.meta("val").participant.to_numpy()
    st = {p: f3.baseline_stats(b[:, 10:18]) for p, b in base.items()}
    med = np.stack([st[p][0] for p in pid]); mad = np.stack([st[p][1] for p in pid])
    pred = f3.focus_score(task[:, 10:18], med, mad)
    r = {"split": "val", "MAE_formula_vs_label": float(np.mean(np.abs(pred - bundle.y("val")))), "max_abs": float(np.max(np.abs(pred - bundle.y("val"))))}
    (out / "formula_check.json").write_text(json.dumps(r, indent=1))
    return r
