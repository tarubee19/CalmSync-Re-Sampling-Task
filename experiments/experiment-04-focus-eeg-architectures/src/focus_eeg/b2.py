"""Calibrated (B2) comparison: every architecture gets the participant's resting calibration windows in the same way.
Runs are idempotent: a finished run (checkpoint + metrics on disk) is reused, so an interrupted job can simply be restarted."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M, train as T
from .data import Bundle, ev3
from .stats import paired_mae_diff


METRIC_COLS = ["MAE", "RMSE", "Pearson", "Spearman", "R2", "bias"]


def collect(out: Path) -> pd.DataFrame:
    """Gather every run's validation metrics into validation_all_runs.csv."""
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/metrics.json"))]
    df = pd.DataFrame(rows)
    df.to_csv(out / "validation_all_runs.csv", index=False, float_format="%.6g")
    return df


def b2_runs(bundle, cfg, out, device, cache, log=print) -> pd.DataFrame:
    """Per architecture: learning-rate grid on the primary seed, then two extra seeds at the best lr (validation only)."""
    for arch in cfg["b2"]["archs"]:
        base = dict(variant="B2", arch=arch, head="LA", primary=True)
        res = [T.run_one({**base, "lr": lr, "seed": cfg["seed"]}, bundle, cfg, out, device, cache, log) for lr in cfg["b2"]["lr_grid"]]
        best = min(res, key=lambda r: r["MAE"])
        for s in cfg["extra_seeds"]:
            T.run_one({**base, "lr": float(best["lr"]), "seed": s}, bundle, cfg, out, device, cache, log)
    return collect(out)


def b2_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = df[df.variant == "B2"]
    rows = []
    for arch in cfg["b2"]["archs"]:
        a = d[d.arch == arch]
        prim = a[a.seed == cfg["seed"]]
        top = prim.loc[prim.MAE.idxmin()]
        runs = a[a.lr == top.lr]
        rows.append({"arch": arch, "lr": float(top.lr), "seeds": len(runs), "parameters": int(top.parameters),
                     "mean_val_MAE": runs.MAE.mean(), "sd_val_MAE": runs.MAE.std(ddof=0), "mean_val_RMSE": runs.RMSE.mean(),
                     "mean_val_Pearson": runs.Pearson.mean(), "mean_val_R2": runs.R2.mean(),
                     "primary_id": top["id"], "cross_rate_eligible": arch in cfg["b2"]["cross_rate_eligible"]})
    return pd.DataFrame(rows).sort_values("mean_val_MAE").reset_index(drop=True)


def b2_select(df, cfg, out: Path) -> dict:
    t = b2_table(df, cfg)
    sel = cfg["selection"]
    lst = t[t.arch.isin(["LSTM1", "LSTM2"])].sort_values("mean_val_MAE")
    ref = lst.iloc[0]
    pr = pd.read_csv(out / "runs" / ref.primary_id / "val_pred.csv.gz")
    res = {"rule": sel, "reference": {"model": f"B2 {ref.arch}", "mean_val_MAE": float(ref.mean_val_MAE), "primary_id": ref.primary_id},
           "candidates": t.to_dict("records"), "comparisons": {}}
    for _, r in t.iterrows():
        pc = pd.read_csv(out / "runs" / r.primary_id / "val_pred.csv.gz")
        assert list(pc.window_id) == list(pr.window_id)
        d = paired_mae_diff(pc.focus, pc.pred, pr.pred, pc.participant, sel["bootstrap_n"], cfg["seed"])
        prim = df[df.id == r.primary_id].iloc[0]; rp = df[df.id == ref.primary_id].iloc[0]
        checks = {"mean_improvement_ge_threshold": bool(ref.mean_val_MAE - r.mean_val_MAE >= sel["min_improvement_mae"]),
                  "paired_ci_excludes_zero_in_favour": bool(d["ci_high"] < 0), "pearson_not_lower": bool(prim.Pearson >= rp.Pearson)}
        res["comparisons"][r.arch] = {"paired_MAE_vs_reference": d, "checks": checks, "meaningful_improvement": all(checks.values())}
    el = t[t.cross_rate_eligible]
    res["selected_for_cross_rate"] = el.iloc[0].to_dict()          # lowest mean validation MAE among models that can run at every rate
    (out / "selection_b2.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def b2_final(bundle: Bundle, cfg: dict, out: Path, sel: dict, device: str) -> pd.DataFrame:
    """Every B2 primary-seed checkpoint (chosen on validation) is evaluated once on test, frozen. Deep4Net at 160 Hz only."""
    rows = []
    for c in sel["candidates"]:
        net, ck = T.load_checkpoint(out / "runs" / c["primary_id"] / "checkpoint.pt", device)
        d = out / "final_b2" / c["arch"]; d.mkdir(parents=True, exist_ok=True)
        meta = bundle.meta("test")
        pred = meta[["participant", "recording", "window_id", "start_s", "focus"]].copy().reset_index(drop=True)
        rates = bundle.rates if c["cross_rate_eligible"] else [160]
        for fs in rates:
            pred[f"pred_{fs}"] = T.predict(net, T.make_inputs(bundle, "test", fs, "B2", ck["scaler"], allow_test=True))
        pred["pred_median"] = ck["train_median_focus"]
        pred.to_csv(d / "predictions_test.csv.gz", index=False, float_format="%.6g")
        if c["cross_rate_eligible"]:
            table, per = ev3.summarise(pred, cfg)
            table.to_csv(d / "metrics_by_rate.csv", index=False, float_format="%.6g")
            per.to_csv(d / "metrics_per_participant.csv", index=False, float_format="%.6g")
            ev3.figures(pred, per, table, pd.read_csv(out / "runs" / c["primary_id"] / "history.csv"), cfg, d / "figures")
        else:
            pd.DataFrame([{"rate": "160", **ev3.metrics(pred.focus, pred.pred_160)}]).to_csv(d / "metrics_by_rate.csv", index=False, float_format="%.6g")
        ckp = out / "runs" / c["primary_id"] / "checkpoint.pt"
        (d / "frozen_checkpoint.json").write_text(json.dumps({
            "run": c["primary_id"], "spec": ck["spec"], "sha256": hashlib.sha256(ckp.read_bytes()).hexdigest(), "parameters": M.n_params(net),
            "rates_evaluated": rates, "retraining_or_finetuning_at_other_rates": False}, indent=1))
        t = pd.read_csv(d / "metrics_by_rate.csv").astype({"rate": str}); t.insert(0, "model", f"B2 {c['arch']}")
        rows.append(t)
    allm = pd.concat(rows)
    allm.to_csv(out / "final_b2" / "all_models_test_metrics.csv", index=False, float_format="%.6g")
    return allm
