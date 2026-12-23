"""Training at 160 Hz on the 45 training participants, early stopping and selection on the 10 validation participants only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import models as M
from .common import Bundle, ev3, f3
from .views import full160

KEYS = {"two_stage_raw_spec30": ("spec30", 0.0), "two_stage_joint_spec30": ("spec30", 1.0),
        "two_stage_raw_spec39": ("spec39", 0.0), "two_stage_joint_spec39": ("spec39", 1.0)}
FORMULA = ["formula_linear", "formula_mlp"]
ALL = FORMULA + list(KEYS)


def fmaxes(cfg):
    return cfg["f6"]["fmax_variants"]


def get_views(bundle, cfg, cache, splits=("train", "val")):
    for s in splits:
        if ("v", s) not in cache:
            cache[("v", s)] = full160(bundle, s, cfg, fmaxes(cfg), allow_test=(s == "test"))
    return [cache[("v", s)] for s in splits]


def run_one(spec: dict, bundle, cfg, out: Path, cache: dict, log=print) -> dict:
    spec = {**spec}; spec["id"] = rid = f"{spec['variant']}_lr{spec['lr']:g}_s{spec['seed']}"
    d = out / "runs" / rid
    if (d / "metrics.json").exists():
        return json.loads((d / "metrics.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    tr, va = get_views(bundle, cfg, cache)
    v = spec["variant"]
    ok_tr = np.isfinite(tr.f8).all(1)
    extra = {}
    if v in FORMULA:
        ztr, zva = tr.z8(), va.z8()
        torch.manual_seed(spec["seed"])
        net = M.FormulaLinear() if v == "formula_linear" else M.FormulaMLP()
        val_fn = lambda n: float(np.mean(np.abs(M.predict_formula(n, zva) - va.y)))
        net, hist = M.fit(net, ztr.astype(np.float32), tr.y, None, None, val_fn, cfg, spec, cfg["f6"]["formula_train"])
        pv = M.predict_formula(net, zva)
        ck = {"state": net.state_dict(), "spec": spec}
        if v == "formula_linear":
            extra["learned_weights"] = (net.lin.weight.detach().numpy()[0] * 1.0).tolist(); extra["learned_bias"] = float(net.lin.bias.detach())
            extra["true_weights"] = [f3.WEIGHTS[n][0] * f3.WEIGHTS[n][1] for n in f3.NAMES]
    else:
        key, wf = KEYS[v]
        prep = M.S.Prep(tr.sp[key][ok_tr], None)
        xf = M.FeatXform(tr.f8[ok_tr])
        net = M.TwoStage(tr.sp[key].shape[1], xf, tuple(cfg["spec"]["hidden"]), cfg["spec"]["dropout"])
        med, mad = tr.stats()
        aux = np.nan_to_num(xf.fwd(tr.f8)).astype(np.float32)
        keep = ok_tr
        xtr = prep(tr.sp[key])[keep].astype(np.float32)
        val_fn = lambda n: float(np.mean(np.abs(M.two_stage_focus(n, prep, va, key)[0] - va.y)))
        net, hist = M.fit(net, xtr, tr.y[keep], aux[keep], (med[keep], mad[keep]), val_fn, cfg, spec,
                          w_focus=wf * cfg["f6"]["joint_focus_weight"], w_aux=1.0)
        pv = M.two_stage_focus(net, prep, va, key)[0]
        ck = {"state": net.state_dict(), "spec": spec, "prep": prep.state(), "xf": xf.state(), "n_in": tr.sp[key].shape[1], "key": key}
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    pd.DataFrame({"window_id": va.meta.window_id, "participant": va.pid, "focus": va.y, "pred": pv}).to_csv(d / "val_pred.csv.gz", index=False, float_format="%.6g")
    torch.save(ck, d / "checkpoint.pt")
    m = {**ev3.metrics(va.y, pv), **spec, "parameters": int(sum(p.numel() for p in net.parameters())),
         "best_epoch": int(np.argmin([h["val_mae"] for h in hist]) + 1), **extra}
    (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return m


def load_net(ck_path: Path, cfg):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    v = ck["spec"]["variant"]
    if v in FORMULA:
        net = M.FormulaLinear() if v == "formula_linear" else M.FormulaMLP()
        net.load_state_dict(ck["state"]); net.eval()
        return net, None, ck
    xf = M.FeatXform.from_state(ck["xf"])
    net = M.TwoStage(ck["n_in"], xf, tuple(cfg["spec"]["hidden"]), cfg["spec"]["dropout"])
    net.load_state_dict(ck["state"]); net.eval()
    return net, M.S.Prep.from_state(ck["prep"]), ck


def train_all(bundle, cfg, out: Path, cache: dict, log=print) -> pd.DataFrame:
    for v in ALL:
        grid = cfg["f6"]["lr_grid_formula"] if v in FORMULA else cfg["f6"]["lr_grid"]
        res = [run_one({"variant": v, "lr": lr, "seed": cfg["seed"]}, bundle, cfg, out, cache, log) for lr in grid]
        best = min(res, key=lambda r: r["MAE"])
        log(f"{v}: best lr {best['lr']:g} val MAE {best['MAE']:.3f}")
        for s in cfg["extra_seeds"]:
            run_one({"variant": v, "lr": float(best["lr"]), "seed": s}, bundle, cfg, out, cache, log)
    return collect(out)


def collect(out: Path) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/metrics.json"))])
    df.to_csv(out / "validation_all_runs.csv", index=False, float_format="%.6g")
    return df


def select(df: pd.DataFrame, cfg, out: Path) -> dict:
    rows = []
    for v in ALL:
        a = df[df.variant == v]
        top = a[a.seed == cfg["seed"]].sort_values("MAE").iloc[0]
        runs = a[a.lr == top.lr]
        rows.append({"variant": v, "kind": "formula_input_upper_bound" if v in FORMULA else "eeg_two_stage", "lr": float(top.lr), "seeds": len(runs),
                     "mean_val_MAE": runs.MAE.mean(), "sd_val_MAE": runs.MAE.std(ddof=0), "mean_val_RMSE": runs.RMSE.mean(),
                     "mean_val_Pearson": runs.Pearson.mean(), "primary_id": top["id"]})
    t = pd.DataFrame(rows)
    cand = t[t.kind == "eeg_two_stage"].sort_values("mean_val_MAE")
    res = {"variants": t.to_dict("records"), "selected_two_stage": cand.iloc[0].to_dict(),
           "rule": "two-stage EEG model with the lowest mean validation MAE over 3 seeds; the formula-input models are reported separately as upper bounds"}
    (out / "selection.json").write_text(json.dumps(res, indent=1, default=float))
    return res
