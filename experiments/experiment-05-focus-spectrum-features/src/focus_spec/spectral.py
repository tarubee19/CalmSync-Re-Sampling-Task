"""Rate-independent spectrum inputs, calibration, MLP, training and frozen multi-rate evaluation.

Input per window: log10 Welch power (1 s Hann segments, 50 % overlap) in fixed 1 Hz bins fmin..fmax for Fp1 and Fp2.
The bins are in Hz, so the same 4 s of EEG gives the same input at 160, 100, 80 and 320 Hz up to resampling error.
Calibration: the participant's own resting windows (same rate) give a mean log spectrum b; the model sees [s - b, s].
Variants: ``spectrum`` (all bins) and ``pcaK`` (top K principal components of the standardised input, fitted on the
160 Hz training windows only). Only raw EEG enters; the eight Focus features and labels are never inputs.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal as sg
from torch import nn

from .common import Bundle, ev3, paired_mae_diff


def log_spectrum(x: np.ndarray, fs: int, fmin: float, fmax: float) -> np.ndarray:
    """N x 2 x T windows -> N x 2 x B log10 power density in bins fmin..fmax Hz."""
    n = int(round(fs))
    f, p = sg.welch(np.asarray(x, np.float64), fs=fs, window="hann", nperseg=n, noverlap=n // 2, axis=-1)
    m = (f >= fmin - 1e-9) & (f <= fmax + 1e-9)
    return np.log10(p[..., m] + 1e-12).astype(np.float32)


def calibrated(bundle: Bundle, split: str, fs: int, cfg: dict, allow_test: bool = False) -> np.ndarray:
    """N x (2*B*2) raw (unstandardised) inputs [s - b, s] for every task window of the split."""
    sp = cfg["spec"]
    s = log_spectrum(bundle.windows(split, fs, allow_test), fs, sp["fmin_hz"], sp["fmax_hz"])
    base = {p: log_spectrum(w, fs, sp["fmin_hz"], sp["fmax_hz"]).mean(0) for p, w in bundle.baseline(split, fs, allow_test).items()}
    b = np.stack([base[p] for p in bundle.meta(split).participant])
    return np.concatenate([(s - b).reshape(len(s), -1), s.reshape(len(s), -1)], 1)


class Prep:
    """Standardiser (+ optional PCA) fitted on the 160 Hz training inputs only."""

    def __init__(self, x_train: np.ndarray, k: int | None):
        self.mu, self.sd = x_train.mean(0), np.maximum(x_train.std(0), 1e-6)
        self.k, self.comp = k, None
        if k:
            z = (x_train - self.mu) / self.sd
            _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
            self.comp = vt[:k].T.astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.mu) / self.sd).astype(np.float32)
        return z @ self.comp if self.k else z

    def state(self) -> dict:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "k": self.k, "comp": None if self.comp is None else self.comp.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "Prep":
        o = cls.__new__(cls)
        o.mu, o.sd, o.k = np.asarray(s["mu"]), np.asarray(s["sd"]), s["k"]
        o.comp = None if s["comp"] is None else np.asarray(s["comp"], np.float32)
        return o


def variant_k(v: str) -> int | None:
    return None if v == "spectrum" else int(v.replace("pca", ""))


class SpecNet(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, 1)

    def forward(self, x):
        return 100.0 * torch.sigmoid(self.out(self.body(x)).squeeze(1))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def predict(net: nn.Module, x: np.ndarray) -> np.ndarray:
    net.eval()
    return net(torch.from_numpy(np.ascontiguousarray(x, np.float32))).numpy()


def fit(spec: dict, xtr, ytr, xva, yva, cfg: dict, log=print):
    """Experiment 3 recipe: Adam, weight decay, Huber, clipping, early stopping on validation MAE."""
    t = cfg["train"]
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    net = SpecNet(xtr.shape[1], cfg["spec"]["hidden"], cfg["spec"]["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=spec["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.HuberLoss(delta=t["huber_delta"])
    X, Y = torch.from_numpy(xtr), torch.as_tensor(ytr, dtype=torch.float32)
    gen = torch.Generator().manual_seed(spec["seed"])
    best, best_state, best_pred, wait, hist = np.inf, None, None, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        if wait >= t["patience"]:
            break
        net.train(); total = 0.0
        for idx in torch.randperm(len(X), generator=gen).split(t["batch"]):
            opt.zero_grad()
            loss = loss_fn(net(X[idx]), Y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
            opt.step()
            total += loss.item() * len(idx)
        pv = predict(net, xva)
        mae = float(np.mean(np.abs(pv - yva)))
        hist.append({"epoch": epoch, "train_loss": total / len(X), "val_mae": mae})
        if mae < best - 1e-3:
            best, best_state, best_pred, wait = mae, copy.deepcopy(net.state_dict()), pv.copy(), 0
        else:
            wait += 1
    net.load_state_dict(best_state)
    return net, hist, best_pred


def run_id(s: dict) -> str:
    return f"{s['variant']}_lr{s['lr']:g}_s{s['seed']}"


def run_one(spec: dict, bundle: Bundle, cfg: dict, out: Path, cache: dict, log=print) -> dict:
    spec = {**spec}; spec["id"] = rid = run_id(spec)
    d = out / "runs" / rid
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    if "raw" not in cache:
        cache["raw"] = (calibrated(bundle, "train", 160, cfg), calibrated(bundle, "val", 160, cfg))
    xtr_raw, xva_raw = cache["raw"]
    key = ("prep", spec["variant"])
    if key not in cache:
        cache[key] = Prep(xtr_raw, variant_k(spec["variant"]))
    prep = cache[key]
    ytr, yva = bundle.y("train"), bundle.y("val")
    net, hist, pv = fit(spec, prep(xtr_raw), ytr, prep(xva_raw), yva, cfg, log)
    meta = bundle.meta("val")
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    pd.DataFrame({"window_id": meta.window_id, "participant": meta.participant, "focus": yva, "pred": pv}).to_csv(
        d / "val_pred.csv.gz", index=False, float_format="%.6g")
    torch.save({"state": net.state_dict(), "spec": spec, "prep": prep.state(), "n_in": int(prep(xtr_raw[:1]).shape[1]),
                "train_median_focus": float(np.median(ytr))}, d / "checkpoint.pt")
    m = {**ev3.metrics(yva, pv), **spec, "parameters": n_params(net), "inputs": int(prep(xva_raw[:1]).shape[1]),
         "best_epoch": int(np.argmin([h["val_mae"] for h in hist]) + 1), "epochs_run": len(hist)}
    q = pd.DataFrame({"p": meta.participant, "e": np.abs(pv - yva)}).groupby("p").e.mean()
    m["participant_MAE_mean"], m["participant_MAE_sd"] = float(q.mean()), float(q.std())
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def load_checkpoint(path: Path, cfg: dict):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = SpecNet(ck["n_in"], cfg["spec"]["hidden"], cfg["spec"]["dropout"])
    net.load_state_dict(ck["state"])
    return net.eval(), Prep.from_state(ck["prep"]), ck


def collect(out: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/metrics.json"))]
    df = pd.DataFrame(rows)
    df.to_csv(out / "validation_all_runs.csv", index=False, float_format="%.6g")
    return df


def train_all(bundle, cfg, out, cache, log=print) -> pd.DataFrame:
    """Per variant: learning-rate grid on the primary seed, then two extra seeds at the best rate (validation only)."""
    for v in cfg["spec"]["variants"]:
        res = [run_one({"variant": v, "lr": lr, "seed": cfg["seed"]}, bundle, cfg, out, cache, log) for lr in cfg["spec"]["lr_grid"]]
        best = min(res, key=lambda r: r["MAE"])
        for s in cfg["extra_seeds"]:
            run_one({"variant": v, "lr": float(best["lr"]), "seed": s}, bundle, cfg, out, cache, log)
    return collect(out)


def select(df: pd.DataFrame, cfg: dict, out: Path) -> dict:
    rows = []
    for v in cfg["spec"]["variants"]:
        a = df[df.variant == v]
        prim = a[a.seed == cfg["seed"]]
        top = prim.loc[prim.MAE.idxmin()]
        runs = a[a.lr == top.lr]
        rows.append({"variant": v, "lr": float(top.lr), "seeds": len(runs), "parameters": int(top.parameters), "inputs": int(top.inputs),
                     "mean_val_MAE": runs.MAE.mean(), "sd_val_MAE": runs.MAE.std(ddof=0), "mean_val_RMSE": runs.RMSE.mean(),
                     "mean_val_Pearson": runs.Pearson.mean(), "mean_val_R2": runs.R2.mean(), "primary_id": top["id"]})
    t = pd.DataFrame(rows).sort_values("mean_val_MAE").reset_index(drop=True)
    res = {"candidates": t.to_dict("records"), "selected": t.iloc[0].to_dict(),
           "rule": "lowest mean validation MAE over 3 seeds at the best learning rate; test is not used"}
    (out / "selection.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def final(bundle: Bundle, cfg: dict, out: Path, sel: dict) -> pd.DataFrame:
    """Each variant's primary checkpoint, frozen, evaluated once on the 9 test participants at every rate."""
    rows = []
    for c in sel["candidates"]:
        net, prep, ck = load_checkpoint(out / "runs" / c["primary_id"] / "checkpoint.pt", cfg)
        d = out / "final" / c["variant"]; d.mkdir(parents=True, exist_ok=True)
        pred = bundle.meta("test")[["participant", "recording", "window_id", "start_s", "focus"]].copy().reset_index(drop=True)
        for fs in bundle.rates:
            pred[f"pred_{fs}"] = predict(net, prep(calibrated(bundle, "test", fs, cfg, allow_test=True)))
        pred["pred_median"] = ck["train_median_focus"]
        pred.to_csv(d / "predictions_test.csv.gz", index=False, float_format="%.6g")
        table, per = ev3.summarise(pred, cfg)
        table.to_csv(d / "metrics_by_rate.csv", index=False, float_format="%.6g")
        per.to_csv(d / "metrics_per_participant.csv", index=False, float_format="%.6g")
        ckp = out / "runs" / c["primary_id"] / "checkpoint.pt"
        (d / "frozen_checkpoint.json").write_text(json.dumps({"run": c["primary_id"], "sha256": hashlib.sha256(ckp.read_bytes()).hexdigest(),
                                                              "retraining_or_finetuning_at_other_rates": False}, indent=1))
        t = pd.read_csv(d / "metrics_by_rate.csv").astype({"rate": str}); t.insert(0, "model", f"Spectrum {c['variant']}")
        rows.append(t)
    allm = pd.concat(rows)
    allm.to_csv(out / "final" / "all_variants_test_metrics.csv", index=False, float_format="%.6g")
    return allm


def vs_experiment4(cfg: dict, out: Path) -> pd.DataFrame:
    """Paired participant-bootstrap MAE difference (spectrum model - Experiment 4 model) on the same 9 test participants.
    Descriptive only; the spectrum model is the validation-selected variant, Experiment 4 models are its calibrated raw-EEG ones."""
    sel = json.loads((out / "selection.json").read_text())["selected"]["variant"]
    mine = pd.read_csv(out / "final" / sel / "predictions_test.csv.gz")
    e4 = Path(cfg["exp4_results_path"]) / "final_b2"
    rows = []
    for arch in ["LSTM1", "ShallowFBCSPNet", "EEGNet", "LSTM2"]:
        theirs = pd.read_csv(e4 / arch / "predictions_test.csv.gz")
        assert list(theirs.window_id) == list(mine.window_id)
        for fs in [160, 100, 80, 320]:
            d = paired_mae_diff(mine.focus, mine[f"pred_{fs}"], theirs[f"pred_{fs}"], mine.participant, cfg["selection"]["bootstrap_n"], cfg["seed"])
            rows.append({"spectrum_variant": sel, "vs": f"B2 {arch}", "rate": fs, **d})
    df = pd.DataFrame(rows)
    df.to_csv(out / "final" / "vs_experiment4.csv", index=False, float_format="%.5g")
    return df
