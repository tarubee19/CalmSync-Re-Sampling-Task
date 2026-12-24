from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import models as XM
from .common import Bundle, M6, T6, V6, ev3, f3
from .featlayer import FeatureLayer

FMAX = {"spec39": 39, "spec45": 45}


def get_data(bundle, cfg, split, allow=False):
    """Raw 160 Hz windows, resting windows, exact entropies and the Experiment 5/6 view (features, spectra) of a split."""
    v = V6.full160(bundle, split, cfg, FMAX, allow)
    x = bundle.windows(split, 160, allow).astype(np.float32)
    rest = {p: w.astype(np.float32) for p, w in bundle.baseline(split, 160, allow).items()}
    return {"v": v, "x": x, "rest": rest}


@torch.no_grad()
def exact_sw(layer, x):
    return torch.cat([layer(torch.from_numpy(x[i:i + 2048]))[:, 6:8].float() for i in range(0, len(x), 2048)]).numpy()


@torch.no_grad()
def feats_A(net, layer, x):
    net.eval()
    out = []
    for i in range(0, len(x), 2048):
        xb = torch.from_numpy(x[i:i + 2048])
        out.append(net(xb, layer(xb)[:, 6:8].float()).numpy())
    return np.concatenate(out).astype(np.float64)


def focus_A(net, layer, x, rest, pid):
    fp = feats_A(net, layer, x)
    st = {p: f3.baseline_stats(f[np.isfinite(f).all(1)]) for p, f in ((p, feats_A(net, layer, r)) for p, r in rest.items())}
    med = np.stack([st[p][0] for p in pid]); mad = np.stack([st[p][1] for p in pid])
    return f3.focus_score(fp, med, mad), fp


def _t(xf, raw: torch.Tensor):
    c = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return (torch.asinh(raw / c(xf.scale)) - c(xf.mu)) / c(xf.sd)


def fit_A(tr, va, cfg, spec, layer, log=print):
    f = cfg["fx"]; t = f["train"]
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    ok = np.isfinite(tr["v"].f8).all(1)
    xf = M6.FeatXform(tr["v"].f8[ok])
    net = XM.LearnableBands(xf, T=tr["x"].shape[-1])
    sw_tr = exact_sw(layer, tr["x"])
    X, SW, Y = torch.from_numpy(tr["x"][ok]), torch.from_numpy(sw_tr[ok]), torch.from_numpy(xf.fwd(tr["v"].f8[ok]))
    opt = torch.optim.Adam([{"params": [net.edges], "lr": 0.05}, {"params": [net.log_gain], "lr": spec["lr"]}])
    hub = nn.HuberLoss(delta=1.0); gen = torch.Generator().manual_seed(spec["seed"])
    best, state, wait, hist = np.inf, None, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        if wait >= t["patience"]:
            break
        net.train(); tot = 0.0
        for idx in torch.randperm(len(X), generator=gen).split(t["batch"]):
            opt.zero_grad()
            loss = hub(_t(xf, net(X[idx], SW[idx])), Y[idx])
            loss.backward(); opt.step(); tot += float(loss.detach()) * len(idx)
        mae = float(np.mean(np.abs(focus_A(net, layer, va["x"], va["rest"], va["v"].pid)[0] - va["v"].y)))
        hist.append({"epoch": epoch, "train_loss": tot / len(X), "val_mae": mae,
                     **{f"{k}_{e}": ed[i] for k, ed in net.learned_edges().items() for i, e in enumerate(("lo_hz", "hi_hz"))}})
        if mae < best - 1e-3:
            best, state, wait = mae, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
    net.load_state_dict(state)
    return net, xf, hist


def rd_data(d, key):
    v = d["v"]
    return rest_x(v, key)


def rest_x(v, key):
    return XM.rest_diff_inputs(v.sp[key], v.rest_sp[key], v.pid)


def fit_D(tr, va, cfg, spec, key, log=print):
    f = cfg["fx"]; tcfg = {**cfg["train"], **f["train"]}
    v = tr["v"]
    Xr = rest_x(v, key); ztr = np.clip(v.z8(), -5, 5)
    ok = np.isfinite(Xr).all(1) & np.isfinite(ztr).all(1)
    prep = M6.S.Prep(Xr[ok], None)
    net = XM.RestDiff(Xr.shape[1], tuple(f.get("hidden", [128, 64])), f.get("dropout", 0.1))
    aux = (ztr * net.wn.numpy()).astype(np.float32)
    Xva = prep(rest_x(va["v"], key))
    val_fn = lambda n: float(np.mean(np.abs(predict_D(n, Xva) - va["v"].y)))
    net, hist = M6.fit(net, prep(Xr[ok]).astype(np.float32), v.y[ok], aux[ok], None, val_fn, {"train": tcfg}, spec, w_focus=0.0, w_aux=1.0)
    return net, prep, hist


@torch.no_grad()
def predict_D(net, X):
    net.eval()
    return net(torch.from_numpy(np.ascontiguousarray(X, np.float32)))[0].numpy()
