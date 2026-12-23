"""Models and training.

formula_linear : 100*sigmoid(w . z + b) on the formula's eight robust-z inputs. Same structure as the Focus formula, so it should
                 recover the published weights. Uses the formula's own inputs: an upper bound, not an EEG-only result.
formula_mlp    : the Experiment 5 MLP (8 -> 16 -> 1) on the same eight inputs.
two_stage_*    : stage 1 predicts the eight formula features of a window from its log-spectrum (no baseline needed, the features are
                 properties of the window). Stage 2 is the fixed Focus formula: the person's resting windows go through stage 1 as
                 well, their median/MAD give the baseline, robust z -> weighted sum -> 100*sigmoid. No formula weight is learned.
                 ``_joint`` adds an end-to-end Focus loss to the feature loss.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import torch
from torch import nn

from .common import S, f3

W = torch.tensor([f3.WEIGHTS[n][0] * f3.WEIGHTS[n][1] for n in f3.NAMES], dtype=torch.float32)


def focus_from_raw(raw: torch.Tensor, med: torch.Tensor, mad: torch.Tensor) -> torch.Tensor:
    ok = mad > 1e-12
    z = torch.where(ok, (raw - med) / (1.4826 * torch.where(ok, mad, torch.ones_like(mad))), torch.zeros_like(raw)).clamp(-5, 5)
    return 100 * torch.sigmoid((z * W).sum(1))


class FormulaLinear(nn.Module):
    def __init__(self, n_in=8):
        super().__init__(); self.lin = nn.Linear(n_in, 1)

    def forward(self, x, ext=None):
        return 100 * torch.sigmoid(self.lin(x).squeeze(1)), None


class FormulaMLP(nn.Module):
    def __init__(self, n_in=8):
        super().__init__(); self.net = S.SpecNet(n_in, [16], 0.0)

    def forward(self, x, ext=None):
        return self.net(x), None


class FeatXform:
    """asinh(x / scale) then standardise, per feature. Invertible, handles heavy tails and any sign."""

    def __init__(self, raw: np.ndarray):
        self.scale = np.maximum(np.nanmedian(np.abs(raw), 0), 1e-9)
        t = np.arcsinh(raw / self.scale)
        self.mu, self.sd = np.nanmean(t, 0), np.maximum(np.nanstd(t, 0), 1e-6)

    def fwd(self, raw):
        return ((np.arcsinh(raw / self.scale) - self.mu) / self.sd).astype(np.float32)

    def inv(self, t):
        return np.sinh(np.asarray(t, np.float64) * self.sd + self.mu) * self.scale

    def inv_t(self, t: torch.Tensor) -> torch.Tensor:
        c = lambda a: torch.as_tensor(a, dtype=torch.float32)
        return torch.sinh(t * c(self.sd) + c(self.mu)) * c(self.scale)

    def state(self):
        return {k: getattr(self, k).tolist() for k in ("scale", "mu", "sd")}

    @classmethod
    def from_state(cls, s):
        o = cls.__new__(cls)
        for k, v in s.items():
            setattr(o, k, np.asarray(v))
        return o


class TwoStage(nn.Module):
    def __init__(self, n_in, xf: FeatXform, hidden=(64, 32), dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.body, self.out, self.xf = nn.Sequential(*layers), nn.Linear(d, 8), xf

    def feats_t(self, x):
        return self.out(self.body(x))

    def forward(self, x, ext=None):
        t = self.feats_t(x)
        if ext is None:
            return None, t
        med, mad = ext
        return focus_from_raw(self.xf.inv_t(t), med, mad), t


@torch.no_grad()
def predict_feats(net: TwoStage, prep, x: np.ndarray) -> np.ndarray:
    net.eval()
    t = net.feats_t(torch.from_numpy(np.ascontiguousarray(prep(x), np.float32))).numpy()
    return net.xf.inv(t)


def two_stage_focus(net: TwoStage, prep, view, key: str):
    """Inference as deployed: task and resting windows go through stage 1; rest gives the baseline; stage 2 is the fixed formula."""
    fp = predict_feats(net, prep, view.sp[key])
    rest = {p: predict_feats(net, prep, x) for p, x in view.rest_sp[key].items()}
    st = {p: f3.baseline_stats(r) for p, r in rest.items()}
    med = np.stack([st[p][0] for p in view.pid]); mad = np.stack([st[p][1] for p in view.pid])
    return f3.focus_score(fp, med, mad), fp


@torch.no_grad()
def predict_formula(net, z: np.ndarray) -> np.ndarray:
    net.eval()
    return net(torch.from_numpy(np.ascontiguousarray(z, np.float32)))[0].numpy()


def fit(net, X, y, aux, ext, val_fn, cfg, spec, tr_over=None, w_focus=1.0, w_aux=1.0):
    """Experiment 3 recipe (Adam, weight decay, Huber, clipping, early stopping on validation Focus MAE) for any of the nets above."""
    t = {**cfg["train"], **(tr_over or {})}
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    opt = torch.optim.Adam(net.parameters(), lr=spec["lr"], weight_decay=t["weight_decay"])
    hf, ha = nn.HuberLoss(delta=t["huber_delta"]), nn.HuberLoss(delta=1.0)
    X, Y = torch.from_numpy(X), torch.as_tensor(y, dtype=torch.float32)
    A = None if aux is None else torch.from_numpy(aux)
    E = None if ext is None else tuple(torch.as_tensor(e, dtype=torch.float32) for e in ext)
    gen = torch.Generator().manual_seed(spec["seed"])
    best, best_state, wait, hist = np.inf, None, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        if wait >= t["patience"]:
            break
        net.train(); tot = 0.0
        for idx in torch.randperm(len(X), generator=gen).split(t["batch"]):
            opt.zero_grad()
            f, a = net(X[idx], None if E is None else (E[0][idx], E[1][idx]))
            loss = 0.0
            if f is not None and w_focus > 0:
                loss = loss + w_focus * hf(f, Y[idx])
            if a is not None and A is not None and w_aux > 0:
                loss = loss + w_aux * ha(a, A[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
            opt.step(); tot += float(loss.detach()) * len(idx)
        mae = float(val_fn(net))
        hist.append({"epoch": epoch, "train_loss": tot / len(X), "val_mae": mae})
        if mae < best - 1e-3:
            best, best_state, wait = mae, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
    net.load_state_dict(best_state)
    return net, hist


def focus_from_z(z: np.ndarray) -> np.ndarray:
    return 100.0 / (1.0 + np.exp(-(np.asarray(z, float) * W.numpy().astype(float)).sum(1)))
