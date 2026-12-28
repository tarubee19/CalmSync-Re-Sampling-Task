"""Two-stage MLP trained on augmented windows whose labels are recomputed exactly.

Stage 1 (learned): window -> Welch spectrum (1-45 Hz, both channels) -> MLP -> the eight Focus features.
Stage 2 (fixed, the CalmSync book): baseline from the person's resting windows, robust z-scores, weights, sigmoid.

The eight features belong to one window (no baseline needed), so stage 1 can be trained on any window.  New windows are made from the real
training windows (amplitude scaling, channel swap, sign flip, time reversal, a mixture of two windows) and labelled by the exact torch feature
layer (`featlayer.py`, equal to the numpy features of Experiments 3-6 to ~1e-15).  No definition, formula or weight is changed; validation and
test windows are never augmented; the model is selected on validation participants only.
Each model is scored as deployed (all eight features predicted) and as "hybrid" (the two entropies taken from the exact layer).
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import M6, V6, dg, f3
from .featlayer import FeatureLayer

W8 = M6.W
LOSS_W = (W8.abs() / W8.abs().mean()).clamp_min(0.25)        # "weighted" variant: features weighted like in the Focus formula
FMAX = {"spec39": 39, "spec45": 45}


def get_data(bundle, cfg, split, allow=False):
    """Raw 160 Hz windows, resting windows and the Experiment 5/6 view (numpy features, labels) of a split."""
    v = V6.full160(bundle, split, cfg, FMAX, allow)
    x = bundle.windows(split, 160, allow).astype(np.float32)
    rest = {p: w.astype(np.float32) for p, w in bundle.baseline(split, 160, allow).items()}
    return {"v": v, "x": x, "rest": rest}


def tfwd(xf, raw: torch.Tensor) -> torch.Tensor:
    c = lambda a: torch.as_tensor(a, dtype=raw.dtype)
    return (torch.asinh(raw / c(xf.scale)) - c(xf.mu)) / c(xf.sd)


def tinv(xf, t: torch.Tensor) -> torch.Tensor:
    c = lambda a: torch.as_tensor(a, dtype=t.dtype)
    return torch.sinh(t.clamp(-8, 8) * c(xf.sd) + c(xf.mu)) * c(xf.scale)


def augment(pool: torch.Tensor, bs: int, g: torch.Generator) -> torch.Tensor:
    """A batch of new windows made from real training windows (labels come from the exact feature layer)."""
    n = len(pool)
    x = pool[torch.randint(n, (bs,), generator=g)].clone()
    y = pool[torch.randint(n, (bs,), generator=g)]
    a = torch.rand(bs, generator=g) * 0.5 + 0.5
    mix = torch.rand(bs, generator=g) < 0.5
    x = torch.where(mix[:, None, None], a[:, None, None] * x + torch.sqrt(1 - a ** 2)[:, None, None] * y, x)
    swap = torch.rand(bs, generator=g) < 0.5
    x = torch.where(swap[:, None, None], x.flip(1), x)
    x = x * torch.where(torch.rand(bs, 2, 1, generator=g) < 0.5, -1.0, 1.0)
    rev = torch.rand(bs, generator=g) < 0.5
    x = torch.where(rev[:, None, None], x.flip(-1), x)
    return x * torch.exp((torch.rand(bs, 1, 1, generator=g) - 0.5) * 0.6)                 # amplitude x 0.74 .. 1.35


class Stage1(nn.Module):
    """window (N x 2 x T, µV) -> eight features in transformed space."""

    def __init__(self, kind, layer: FeatureLayer, xf, hidden, dropout=0.1, ref=None):
        super().__init__()
        self.kind, self.layer, self.xf = kind, layer, xf
        self.bins = slice(1, 46)
        nin = 90 if kind == "mlp_log" else 180
        self.register_buffer("mu", torch.zeros(nin)); self.register_buffer("sd", torch.ones(nin))
        layers, d = [], nin
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, 8)
        if ref is not None:
            with torch.no_grad():
                z = self.raw_inputs(ref)
                self.mu.copy_(z.mean(0)); self.sd.copy_(z.std(0).clamp_min(1e-6))

    def raw_inputs(self, x):
        P = self.layer.psd(x.double())[..., self.bins].float().flatten(1)
        lg = torch.log10(P.clamp_min(1e-9))
        return lg if self.kind == "mlp_log" else torch.cat([lg, torch.asinh(P / 10.0)], 1)       # log power, plus linear (asinh) power

    def forward(self, x):
        return self.out(self.body((self.raw_inputs(x) - self.mu) / self.sd))

    def raw(self, x):
        return tinv(self.xf, self.forward(x).double())


@torch.no_grad()
def feats(model, x: np.ndarray):
    model.eval()
    return np.concatenate([model.raw(torch.from_numpy(x[i:i + 2048])).numpy() for i in range(0, len(x), 2048)]).astype(np.float64)


@torch.no_grad()
def exact(layer, x):
    return np.concatenate([layer(torch.from_numpy(x[i:i + 2048])).numpy() for i in range(0, len(x), 2048)])


def focus(model, layer, d, cache=None):
    """Focus predictions as deployed and 'hybrid' (entropies from the exact layer) on a data dict from get_data."""
    v = d["v"]
    ft = feats(model, d["x"]); fr = {p: feats(model, r) for p, r in d["rest"].items()}
    ex = cache or {"t": exact(layer, d["x"]), "r": {p: exact(layer, r) for p, r in d["rest"].items()}}
    res = {}
    for name, (a, b) in (("deployed", (ft, fr)), ("hybrid", (np.c_[ft[:, :6], ex["t"][:, 6:]], {p: np.c_[f[:, :6], ex["r"][p][:, 6:]] for p, f in fr.items()}))):
        st = {p: f3.baseline_stats(f[np.isfinite(f).all(1)]) for p, f in b.items()}
        med = np.stack([st[p][0] for p in v.pid]); mad = np.stack([st[p][1] for p in v.pid])
        res[name] = f3.focus_score(a, med, mad)
    return res, ex


def train_variant(kind, tr, va, cfg, layer, xf, out: Path, seed=0, steps=None, log=print, name=None, **kw):
    m6 = cfg["mlp"]; bs = m6["batch"]; name = name or kind
    d = out / f"{name}_s{seed}"
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    pool = torch.from_numpy(tr["x"])
    hidden = tuple(kw.get("hidden", m6["hidden"][kind]))
    model = Stage1(kind, layer, xf, hidden, m6["dropout"], ref=pool[torch.randperm(len(pool))[:4096]])
    opt = torch.optim.Adam(model.parameters(), lr=kw.get("lr", m6["lr"]), weight_decay=1e-5)
    lw = LOSS_W.double() if kw.get("weighted") else torch.ones(8, dtype=torch.float64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, state, hist, t0, cache = np.inf, None, [], time.time(), None
    for step in range(1, steps + 1):
        model.train()
        x = augment(pool, bs, g)
        with torch.no_grad():
            y = tfwd(xf, layer(x).double()); ok = torch.isfinite(y).all(1)          # exact labels of the new windows
        t = model(x).double()
        loss = (nn.functional.huber_loss(t[ok], y[ok], delta=1.0, reduction="none") * lw).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % m6["eval_every"] == 0 or step == steps:
            r, cache = focus(model, layer, va, cache)
            mae = float(np.mean(np.abs(r["deployed"] - va["v"].y))); hy = float(np.mean(np.abs(r["hybrid"] - va["v"].y)))
            hist.append({"step": step, "loss": float(loss.detach()), "val_mae": mae, "val_mae_hybrid": hy, "sec": time.time() - t0})
            log(f"{name} s{seed} step {step}: loss {float(loss.detach()):.4f} val MAE {mae:.3f} hybrid {hy:.3f}")
            if mae < best:
                best, state = mae, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    torch.save({"state": state, "kind": kind, "xf": xf.state(), "hidden": list(hidden), "dropout": m6["dropout"]}, d / "checkpoint.pt")
    h = pd.DataFrame(hist).sort_values("val_mae").iloc[0]
    m = {"variant": name, "kind": kind, "seed": seed, "steps": steps, "val_MAE": float(h.val_mae), "val_MAE_hybrid": float(h.val_mae_hybrid),
         "best_step": int(h.step), "seconds": float(hist[-1]["sec"]), **kw}
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def train(bundle, cfg, out: Path, log=print) -> pd.DataFrame:
    """Every variant of the config with every seed; validation participants select the checkpoint."""
    r = out / "runs"; r.mkdir(exist_ok=True, parents=True)
    layer = FeatureLayer(cfg)
    tr, va = get_data(bundle, cfg, "train"), get_data(bundle, cfg, "val")
    xf = M6.FeatXform(tr["v"].f8[np.isfinite(tr["v"].f8).all(1)])
    rows = []
    for v in cfg["mlp"]["variants"]:
        for seed in cfg["mlp"]["seeds"]:
            kw = {k: x for k, x in v.items() if k not in ("name", "kind", "steps")}
            m = train_variant(v["kind"], tr, va, cfg, layer, xf, r, seed=seed, name=v["name"], steps=v["steps"], log=log, **kw)
            rows.append({"name": v["name"], "seed": seed, **{k: m[k] for k in ("val_MAE", "val_MAE_hybrid", "best_step", "seconds")}})
            log(f"== {v['name']} seed {seed}: val MAE {m['val_MAE']:.3f} hybrid {m['val_MAE_hybrid']:.3f}")
    df = pd.DataFrame(rows); df.to_csv(out / "validation_per_seed.csv", index=False, float_format="%.5g")
    return df


def names(cfg):
    return [f"{v['name']}_s{s}" for v in cfg["mlp"]["variants"] for s in cfg["mlp"]["seeds"]]


def load_model(d: Path, layer):
    ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
    m = Stage1(ck["kind"], layer, M6.FeatXform.from_state(ck["xf"]), tuple(ck["hidden"]), ck.get("dropout", 0.1)); m.load_state_dict(ck["state"])
    m.eval(); return m


def final(bundle, cfg, out: Path, rates=(100, 80, 320), method="fft", log=print) -> pd.DataFrame:
    """Frozen models: the test participants are scored once at 160 Hz, then at other rates (resampled with ``method``, then back to 160 Hz)."""
    layer = FeatureLayer(cfg)
    models = {n: load_model(out / "runs" / n, layer) for n in names(cfg)}
    rows = []
    d = get_data(bundle, cfg, "test", True)
    for n, m in models.items():
        r, _ = focus(m, layer, d)
        for kind in ("deployed", "hybrid"):
            e = r[kind] - d["v"].y
            rows.append({"model": n, "mode": kind, "windows": int(np.isfinite(e).sum()), "MAE": float(np.nanmean(np.abs(e))),
                         "RMSE": float(np.sqrt(np.nanmean(e ** 2))), "mean_shift": float(np.nanmean(e))})
    t = pd.DataFrame(rows); t.to_csv(out / "test_160hz_per_seed.csv", index=False, float_format="%.5g")
    cr = []
    for split in ("val", "test"):
        allow = split == "test"
        idx = dg._sample(bundle.meta(split), cfg["mlp"]["windows_per_participant"], cfg["seed"])
        meta = bundle.meta(split).loc[idx].reset_index(drop=True)
        x160 = bundle.windows(split, 160, allow)[idx].astype(np.float64)
        rest160 = {p: w.astype(np.float64) for p, w in bundle.baseline(split, 160, allow).items() if p in set(meta.participant)}
        for fs in (160, *rates):
            cond = (lambda a: a.astype(np.float32)) if fs == 160 else (lambda a: V6.resample_any(V6.resample_any(a, 160, fs, method, cfg), fs, 160, method, cfg).astype(np.float32))
            dd = {"v": type("V", (), {"pid": meta.participant.to_numpy(), "y": meta.focus.to_numpy().astype(np.float32)})(), "x": cond(x160),
                  "rest": {q: cond(w) for q, w in rest160.items()}}
            for n, m in models.items():
                r, _ = focus(m, layer, dd)
                for kind in ("deployed", "hybrid"):
                    cr.append({"split": split, "model": n, "mode": kind, "rate": fs, "MAE": float(np.nanmean(np.abs(r[kind] - dd["v"].y)))})
        log(f"other-rate test {split} done")
    c = pd.DataFrame(cr); c.to_csv(out / "other_rates.csv", index=False, float_format="%.5g"); return c


def summarize(out: Path) -> str:
    val = pd.read_csv(out / "validation_per_seed.csv")
    t = pd.read_csv(out / "test_160hz_per_seed.csv"); t["variant"] = t.model.str.replace(r"_s\d+$", "", regex=True)
    c = pd.read_csv(out / "other_rates.csv"); c = c[c.split == "test"]; c["variant"] = c.model.str.replace(r"_s\d+$", "", regex=True)
    a = val.groupby("name").agg(val_mean=("val_MAE", "mean"), val_sd=("val_MAE", "std"), val_hybrid_mean=("val_MAE_hybrid", "mean"), seeds=("seed", "size"))
    b = t[t["mode"] == "deployed"].groupby("variant").MAE.agg(test_mean="mean", test_sd="std", test_min="min", test_max="max")
    h = t[t["mode"] == "hybrid"].groupby("variant").MAE.agg(test_hybrid_mean="mean")
    x = c[c["mode"] == "deployed"].pivot_table(index="variant", columns="rate", values="MAE", aggfunc="mean"); x.columns = [f"test_{k}Hz" for k in x.columns]
    res = a.join(b).join(h).join(x).round(3); res.to_csv(out / "summary.csv")
    return res.to_string() + "\n\nper seed (test, 160 Hz)\n" + t[t["mode"] == "deployed"][["model", "MAE", "RMSE", "mean_shift"]].round(3).to_string(index=False)
