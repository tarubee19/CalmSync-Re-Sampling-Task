"""Round 2: models trained on unlimited augmented windows whose labels are recomputed EXACTLY by the torch feature layer.

The eight Focus features are properties of a single window (no baseline needed), so stage 1 can be trained on any window: we create
new windows from the training windows (amplitude scaling, channel swap, sign flip, time reversal, mixtures of two windows) and label
them with the exact layer.  Stage 2 (baseline from the person's resting windows, z-scores, fixed weights, sigmoid) is unchanged.

Variants
  mlp_log        MLP on the log Welch spectrum (1-45 Hz, both channels), like Experiment 6 but trained on augmented data
  mlp_loglin     MLP on log AND linear (asinh) Welch power, larger network
  shallow        ShallowNet-style: learnable temporal filters on the raw window, power per filter (log and linear), MLP head
  welch_bands    the formula's own structure: band power = trapezoid of the exact Welch spectrum inside LEARNED band edges (started wrong,
                 snapped to bins at the end); ratios, entropies and the Focus formula are the fixed CalmSync ones
Each is evaluated as deployed (all eight features predicted) and "hybrid" (the two entropies taken from the exact layer).
Selection uses validation participants only.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import train as XT
from .common import M6, f3
from .featlayer import FeatureLayer

W8 = M6.W
LOSS_W = (W8.abs() / W8.abs().mean()).clamp_min(0.25)


def tfwd(xf, raw: torch.Tensor) -> torch.Tensor:
    c = lambda a: torch.as_tensor(a, dtype=raw.dtype)
    return (torch.asinh(raw / c(xf.scale)) - c(xf.mu)) / c(xf.sd)


def tinv(xf, t: torch.Tensor) -> torch.Tensor:
    c = lambda a: torch.as_tensor(a, dtype=t.dtype)
    return torch.sinh(t.clamp(-8, 8) * c(xf.sd) + c(xf.mu)) * c(xf.scale)


# ---------------------------------------------------------------------------- augmentation
def augment(pool: torch.Tensor, bs: int, g: torch.Generator) -> torch.Tensor:
    n = len(pool)
    x = pool[torch.randint(n, (bs,), generator=g)].clone()
    y = pool[torch.randint(n, (bs,), generator=g)]
    a = torch.rand(bs, generator=g) * 0.5 + 0.5
    mix = torch.rand(bs, generator=g) < 0.5
    x = torch.where(mix[:, None, None], a[:, None, None] * x + torch.sqrt(1 - a ** 2)[:, None, None] * y, x)
    swap = torch.rand(bs, generator=g) < 0.5
    x = torch.where(swap[:, None, None], x.flip(1), x)
    sign = torch.where(torch.rand(bs, 2, 1, generator=g) < 0.5, -1.0, 1.0)
    x = x * sign
    rev = torch.rand(bs, generator=g) < 0.5
    x = torch.where(rev[:, None, None], x.flip(-1), x)
    return x * torch.exp((torch.rand(bs, 1, 1, generator=g) - 0.5) * 0.6)                 # amplitude x 0.74 .. 1.35


# ---------------------------------------------------------------------------- models
class Stage1(nn.Module):
    """Neural stage 1: window (N x 2 x T, µV) -> eight features in transformed space."""

    def __init__(self, kind, layer: FeatureLayer, xf, hidden, dropout=0.1, n_filters=32, k=129, ref=None):
        super().__init__()
        self.kind, self.layer, self.xf = kind, layer, xf
        self.bins = slice(1, 46)
        if kind == "shallow":
            self.conv = nn.Conv1d(2, n_filters, k, padding=k // 2, bias=False)
            nin = 2 * n_filters
        else:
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
        if self.kind == "shallow":
            p = (self.conv(x / 20.0) ** 2).mean(-1)
            return torch.cat([torch.log(p + 1e-6), torch.asinh(p)], 1)
        P = self.layer.psd(x.double())[..., self.bins].float().flatten(1)
        return torch.log10(P.clamp_min(1e-9)) if self.kind == "mlp_log" else torch.cat([torch.log10(P.clamp_min(1e-9)), torch.asinh(P / 10.0)], 1)

    def forward(self, x):
        return self.out(self.body((self.raw_inputs(x) - self.mu) / self.sd))

    def raw(self, x):
        return tinv(self.xf, self.forward(x).double())


class WelchBands(nn.Module):
    """Band power = trapezoid of the exact Welch spectrum between learned edges; all other steps are the CalmSync definitions."""

    def __init__(self, layer: FeatureLayer, xf, init=((3.0, 9.0), (7.0, 14.0), (12.0, 28.0))):
        super().__init__()
        self.layer, self.xf, self.soft = layer, xf, 0.7
        self.edges = nn.Parameter(torch.tensor(init, dtype=torch.float64))
        self.register_buffer("f", torch.tensor(layer.f, dtype=torch.float64))

    def mask(self):
        lo, hi = self.edges[:, :1], self.edges[:, 1:]
        return torch.sigmoid((self.f - lo) / self.soft) * torch.sigmoid((hi - self.f) / self.soft)

    def raw(self, x):
        P = self.layer.psd(x.double())
        m = self.mask(); mm = m[:, :-1] * m[:, 1:]
        seg = (P[..., :-1] + P[..., 1:]) / 2 * (self.f[1:] - self.f[:-1])
        bp = torch.einsum("ncf,kf->nck", seg, mm)
        tot = self.layer.trapz(P, *self.layer.total)
        avg, rel = bp.mean(1), (bp / tot[..., None]).mean(1)
        th, al, be = avg[:, 0], avg[:, 1], avg[:, 2]
        se, we = self.layer.spectral_entropy(P).mean(-1), self.layer.wavelet_entropy(x.double())[:, 0]
        return torch.stack([be / (al + th), th / be, rel[:, 0] / rel[:, 1], al, be, th, se, we], 1)

    def forward(self, x):
        return tfwd(self.xf, self.raw(x))

    def snapped(self):
        return (torch.round(self.edges.detach() - 0.5) + 0.5)

    def bins(self):
        e = self.snapped().numpy()
        return {n: [int(np.ceil(lo)), int(np.floor(hi))] for n, (lo, hi) in zip(("theta", "alpha", "beta"), e)}


# ---------------------------------------------------------------------------- evaluation
@torch.no_grad()
def feats(model, x: np.ndarray, hybrid_from=None):
    model.eval(); out = []
    for i in range(0, len(x), 2048):
        out.append(model.raw(torch.from_numpy(x[i:i + 2048])).numpy())
    f = np.concatenate(out).astype(np.float64)
    return f


@torch.no_grad()
def exact(layer, x):
    return np.concatenate([layer(torch.from_numpy(x[i:i + 2048])).numpy() for i in range(0, len(x), 2048)])


def focus(model, layer, d, cache=None):
    """(MAE as deployed, MAE with the two entropies taken from the exact layer) on a data dict from XT.get_data."""
    v = d["v"]
    ft = feats(model, d["x"]); fr = {p: feats(model, r) for p, r in d["rest"].items()}
    ex = cache or {"t": exact(layer, d["x"]), "r": {p: exact(layer, r) for p, r in d["rest"].items()}}
    res = {}
    for name, (a, b) in (("deployed", (ft, fr)), ("hybrid", (np.c_[ft[:, :6], ex["t"][:, 6:]], {p: np.c_[f[:, :6], ex["r"][p][:, 6:]] for p, f in fr.items()}))):
        st = {p: f3.baseline_stats(f[np.isfinite(f).all(1)]) for p, f in b.items()}
        med = np.stack([st[p][0] for p in v.pid]); mad = np.stack([st[p][1] for p in v.pid])
        p_ = f3.focus_score(a, med, mad)
        res[name] = p_
    return res, ex


# ---------------------------------------------------------------------------- training
def train_variant(kind, tr, va, cfg, layer, xf, out: Path, seed=0, steps=None, log=print, name=None, **kw):
    f2 = cfg["fx2"]; steps = steps or f2["steps"]; bs = f2["batch"]
    name = name or kind
    d = out / f"{name}_s{seed}"
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    pool = torch.from_numpy(tr["x"])
    if kind == "welch_bands":
        model = WelchBands(layer, xf).double()
        opt = torch.optim.Adam([model.edges], lr=0.05)
    else:
        model = Stage1(kind, layer, xf, tuple(kw.get("hidden", f2["hidden"][kind])), f2.get("dropout", 0.1), ref=pool[torch.randperm(len(pool))[:4096]])
        opt = torch.optim.Adam(model.parameters(), lr=kw.get("lr", f2["lr"]), weight_decay=1e-5)
    lw = LOSS_W.double() if kw.get("weighted") else torch.ones(8, dtype=torch.float64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if kind != "welch_bands" else None
    best, state, hist, t0 = np.inf, None, [], time.time()
    cache = None
    for step in range(1, steps + 1):
        model.train()
        if kind == "welch_bands":
            model.soft = 0.7 - 0.55 * min(1.0, step / (0.7 * steps))
        x = pool[torch.randint(len(pool), (bs,), generator=g)] if kw.get("no_aug") else augment(pool, bs, g)      # no_aug: real windows only (ablation)
        with torch.no_grad():
            y = tfwd(xf, layer(x).double()); ok = torch.isfinite(y).all(1)
        t = model(x).double()
        loss = (nn.functional.huber_loss(t[ok], y[ok], delta=1.0, reduction="none") * lw).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if sched:
            sched.step()
        if step % f2["eval_every"] == 0 or step == steps:
            if kind == "welch_bands":
                with torch.no_grad():
                    keep = model.edges.data.clone(); model.edges.data = model.snapped(); sv = model.soft; model.soft = 0.05
                    r, cache = focus(model, layer, va, cache); model.edges.data = keep; model.soft = sv
            else:
                r, cache = focus(model, layer, va, cache)
            mae = float(np.mean(np.abs(r["deployed"] - va["v"].y))); hy = float(np.mean(np.abs(r["hybrid"] - va["v"].y)))
            hist.append({"step": step, "loss": float(loss.detach()), "val_mae": mae, "val_mae_hybrid": hy, "sec": time.time() - t0})
            log(f"{name} s{seed} step {step}: loss {float(loss.detach()):.4f} val MAE {mae:.3f} hybrid {hy:.3f}")
            if mae < best:
                best, state = mae, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    torch.save({"state": state, "kind": kind, "kw": kw, "xf": xf.state(), "hidden": list(kw.get("hidden", cfg["fx2"]["hidden"].get(kind, []))), "dropout": f2.get("dropout", 0.1)}, d / "checkpoint.pt")
    h = pd.DataFrame(hist).sort_values("val_mae").iloc[0]
    m = {"variant": name, "kind": kind, "seed": seed, "steps": steps, "val_MAE": float(h.val_mae), "val_MAE_hybrid": float(h.val_mae_hybrid), "best_step": int(h.step),
         "seconds": float(hist[-1]["sec"]), **{k: v for k, v in kw.items()}}
    if kind == "welch_bands":
        m["learned_edges_raw"] = model.edges.detach().tolist(); m["bins"] = model.bins()
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def run(bundle, cfg, out: Path, only=None, log=print) -> pd.DataFrame:
    out = out / "round2"; out.mkdir(exist_ok=True, parents=True)
    layer = FeatureLayer(cfg)
    tr, va = XT.get_data(bundle, cfg, "train"), XT.get_data(bundle, cfg, "val")
    ok = np.isfinite(tr["v"].f8).all(1)
    xf = M6.FeatXform(tr["v"].f8[ok])
    variants = cfg["fx2"]["variants"]
    rows = []
    for v in variants:
        name = v["name"]
        if only and name not in only:
            continue
        m = train_variant(v["kind"], tr, va, cfg, layer, xf, out, seed=v.get("seed", 0), name=name,
                          steps=v.get("steps"), log=log, **{k: x for k, x in v.items() if k not in ("name", "kind", "seed", "steps")})
        rows.append({"name": name, **m}); log(f"== {name}: val MAE {m['val_MAE']:.3f} hybrid {m['val_MAE_hybrid']:.3f}")
    df = pd.DataFrame(rows); df.to_csv(out / "round2_summary.csv", index=False, float_format="%.5g"); return df


def load_model(d: Path, cfg, layer):
    ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
    xf = M6.FeatXform.from_state(ck["xf"])
    if ck["kind"] == "welch_bands":
        m = WelchBands(layer, xf).double(); m.load_state_dict(ck["state"])
        m.edges.data = m.snapped(); m.soft = 0.05                     # hard bins at the learned (snapped) edges
    else:
        m = Stage1(ck["kind"], layer, xf, tuple(ck.get("hidden") or cfg["fx2"]["hidden"][ck["kind"]]), ck.get("dropout", 0.1)); m.load_state_dict(ck["state"])
    m.eval(); return m


def final(bundle, cfg, out: Path, names, rates=(100, 80, 320), method="fft", log=print, sub="round2") -> pd.DataFrame:
    """Frozen round-2 models: test participants once at 160 Hz, then at other device rates (resampled with ``method`` and back to 160 Hz)."""
    from .common import V6, dg
    import re
    src = out / "round2"; out = out / sub; out.mkdir(exist_ok=True, parents=True); layer = FeatureLayer(cfg)
    models = {n: load_model(src / (n if re.search(r"_s\d+$", n) else f"{n}_s0"), cfg, layer) for n in names}
    rows = []
    d = XT.get_data(bundle, cfg, "test", True)
    for n, m in models.items():
        r, _ = focus(m, layer, d)
        for kind in ("deployed", "hybrid"):
            e = np.abs(r[kind] - d["v"].y)
            rows.append({"model": n, "mode": kind, "split": "test", "rate": 160, "windows": int(np.isfinite(e).sum()), "MAE": float(np.nanmean(e)),
                         "RMSE": float(np.sqrt(np.nanmean((r[kind] - d["v"].y) ** 2))), "mean_shift": float(np.nanmean(r[kind] - d["v"].y))})
    pd.DataFrame(rows).to_csv(out / "round2_test_160hz.csv", index=False, float_format="%.5g")
    cr = []
    for split in ("val", "test"):
        allow = split == "test"
        idx = dg._sample(bundle.meta(split), cfg["fx2"].get("windows_per_participant", 60), cfg["seed"])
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
        log(f"round2 cross-rate {split} done")
    t = pd.DataFrame(cr); t.to_csv(out / "round2_crossrate.csv", index=False, float_format="%.5g"); return t
