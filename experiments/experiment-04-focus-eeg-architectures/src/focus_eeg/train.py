"""Inputs, training and prediction for the three input variants.

variant "task": raw Fp1/Fp2 window, global per-channel scaler fitted on the 160 Hz training windows (as the LSTMs).
variant "B1"  : window normalised with the participant's own R01 mean/SD per channel (architecture unchanged).
variant "B2"  : paired embedding of the task window and the participant's clean R01 windows (shared trunk).
Only raw EEG enters any model; the eight Focus features and the labels are never inputs.
"""
from __future__ import annotations

import copy
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import models as M
from .data import Bundle, ev3, m3


@dataclass
class Inputs:
    x: torch.Tensor                  # N x 2 x T
    pid: torch.Tensor | None = None  # N, row of ``base`` for each window (B2)
    base: torch.Tensor | None = None  # P x Nmax x 2 x T, padded clean baseline windows (B2)
    cnt: torch.Tensor | None = None  # P, number of real baseline windows

    def to(self, device):
        return Inputs(*(None if v is None else v.to(device) for v in (self.x, self.pid, self.base, self.cnt)))


def fit_scaler(x_train160: np.ndarray):
    return m3.fit_scaler(x_train160)


def _scale(x, mean, std):
    return ((x - np.asarray(mean, np.float32)[None, :, None]) / np.asarray(std, np.float32)[None, :, None]).astype(np.float32)


def make_inputs(bundle: Bundle, split: str, fs: int, variant: str, scaler, allow_test: bool = False) -> Inputs:
    x = bundle.windows(split, fs, allow_test)
    pids = bundle.pids(split)
    row = bundle.meta(split).participant.map({p: i for i, p in enumerate(pids)}).to_numpy()
    if variant == "task":
        return Inputs(torch.from_numpy(_scale(x, *scaler)))
    base = bundle.baseline(split, fs, allow_test)
    if variant == "B1":
        mu = np.stack([base[p].mean(axis=(0, 2)) for p in pids]).astype(np.float32)           # P x 2
        sd = np.maximum(np.stack([base[p].std(axis=(0, 2)) for p in pids]), 1e-6).astype(np.float32)
        return Inputs(torch.from_numpy(((x - mu[row][:, :, None]) / sd[row][:, :, None]).astype(np.float32)))
    assert variant == "B2"
    cnt = np.array([len(base[p]) for p in pids])
    store = np.zeros((len(pids), cnt.max(), 2, base[pids[0]].shape[-1]), np.float32)
    for i, p in enumerate(pids):
        store[i, :cnt[i]] = _scale(base[p], *scaler)
    return Inputs(torch.from_numpy(_scale(x, *scaler)), torch.from_numpy(row).long(),
                  torch.from_numpy(store), torch.from_numpy(cnt).long())


@torch.no_grad()
def baseline_embeddings(net, inp: Inputs, batch: int = 512) -> torch.Tensor:
    """Mean embedding of every participant's clean baseline windows (eval mode), P x E."""
    dev = next(net.parameters()).device
    return torch.stack([torch.cat([net.embed(inp.base[i, :n][j:j + batch].to(dev)) for j in range(0, n, batch)]).mean(0)
                        for i, n in enumerate(inp.cnt.tolist())]).cpu()


@torch.no_grad()
def predict(net, inp: Inputs, batch: int = 1024) -> np.ndarray:
    net.eval()
    dev = next(net.parameters()).device
    emb = baseline_embeddings(net, inp)[inp.pid] if net.paired else None
    out = []
    for i in range(0, len(inp.x), batch):
        xb = inp.x[i:i + batch].to(dev)
        out.append((net(xb, emb[i:i + batch].to(dev)) if net.paired else net(xb)).cpu().numpy())
    return np.concatenate(out)


def seed_all(seed: int) -> None:
    m3.seed_all(seed)


def fit(spec: dict, tr: Inputs, y_tr, va: Inputs, y_va, cfg: dict, device: str, log=print):
    """Experiment 3 training recipe (Adam, Huber, clipping, early stopping on validation MAE) for one candidate."""
    t = cfg["train"]
    seed_all(spec["seed"])
    net = M.build(spec, cfg["paired"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=spec["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.HuberLoss(delta=t["huber_delta"])
    tr_d, y_tr_t = tr.to(device), torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(spec["seed"])
    best, best_state, best_pred, wait, hist = np.inf, None, None, 0, []
    K = cfg["paired"]["k_baseline"]
    for epoch in range(1, t["max_epochs"] + 1):
        if wait >= t["patience"]:
            break
        net.train()
        total = 0.0
        for idx in torch.randperm(len(tr.x), generator=gen).split(t["batch"]):
            idx = idx.to(device)
            opt.zero_grad()
            if net.paired:
                u, inv = torch.unique(tr_d.pid[idx], return_inverse=True)
                sel = (torch.rand(len(u), K, device=device) * tr_d.cnt[u][:, None]).long()
                b = tr_d.base[u[:, None], sel]                                      # U x K x 2 x T
                e = net.embed(b.reshape(-1, *b.shape[2:])).view(len(u), K, -1).mean(1)
                pred = net(tr_d.x[idx], e[inv])
            else:
                pred = net(tr_d.x[idx])
            loss = loss_fn(pred, y_tr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
            opt.step()
            total += loss.item() * len(idx)
        pv = predict(net, va)
        va_loss = loss_fn(torch.from_numpy(pv), torch.as_tensor(y_va, dtype=torch.float32)).item()
        va_mae = float(np.mean(np.abs(pv - y_va)))
        hist.append({"epoch": epoch, "train_loss": total / len(tr.x), "val_loss": va_loss, "val_mae": va_mae})
        log(f"  epoch {epoch}: train {total / len(tr.x):.3f} val {va_loss:.3f} val MAE {va_mae:.3f}")
        if va_mae < best - 1e-3:
            best, best_state, best_pred, wait = va_mae, copy.deepcopy(net.state_dict()), pv.copy(), 0
        else:
            wait += 1
    net.load_state_dict(best_state)
    return net, hist, best_pred


def run_id(spec: dict) -> str:
    return f"{spec['variant']}_{spec['arch']}_{spec['head']}_lr{spec['lr']:g}_s{spec['seed']}"


def run_one(spec: dict, bundle: Bundle, cfg: dict, out: Path, device: str, cache: dict, log=print) -> dict:
    """Train one candidate on 160 Hz train windows, early-stop on validation. Idempotent: finished runs are re-read."""
    spec = {**spec}
    spec["id"] = rid = run_id(spec)
    d = out / "runs" / rid
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    log(f"[{rid}]")
    fs = cfg["dataset"]["native_fs"]
    if "scaler" not in cache:
        cache["scaler"] = fit_scaler(bundle.windows("train", fs))
    scaler = cache["scaler"]
    key = ("inputs", spec["variant"])
    if key not in cache:
        cache[key] = (make_inputs(bundle, "train", fs, spec["variant"], scaler),
                      make_inputs(bundle, "val", fs, spec["variant"], scaler))
    tr, va = cache[key]
    y_tr, y_va = bundle.y("train"), bundle.y("val")
    net, hist, pv = fit(spec, tr, y_tr, va, y_va, cfg, device, log)
    meta = bundle.meta("val")
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    pd.DataFrame({"window_id": meta.window_id, "participant": meta.participant, "focus": y_va, "pred": pv}) \
        .to_csv(d / "val_pred.csv.gz", index=False, float_format="%.6g")
    torch.save({"state": net.state_dict(), "spec": spec, "paired": cfg["paired"], "scaler": [np.asarray(s).tolist() for s in scaler],
                "train_median_focus": float(np.median(y_tr)), "torch": str(torch.__version__),
                "braindecode": __import__("braindecode").__version__, "python": platform.python_version()}, d / "checkpoint.pt")
    m = {**ev3.metrics(y_va, pv), **spec, "parameters": M.n_params(net), "best_epoch": int(np.argmin([h["val_mae"] for h in hist]) + 1),
         "epochs_run": len(hist)}
    q = pd.DataFrame({"p": meta.participant, "e": np.abs(pv - y_va)}).groupby("p").e.mean()
    m["participant_MAE_mean"], m["participant_MAE_sd"] = float(q.mean()), float(q.std())
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def load_checkpoint(path: Path, device: str):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = M.build(ck["spec"], ck["paired"]).to(device)
    net.load_state_dict(ck["state"])
    return net.eval(), ck
