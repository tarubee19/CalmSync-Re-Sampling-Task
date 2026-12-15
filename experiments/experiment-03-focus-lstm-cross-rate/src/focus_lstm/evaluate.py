"""Regression metrics, participant bootstrap and figures, all from predictions_test.csv.gz."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    var = p.std() > 1e-12 and y.std() > 1e-12
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "Pearson": stats.pearsonr(y, p)[0] if var else np.nan,
            "Spearman": stats.spearmanr(y, p)[0] if var else np.nan,
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "bias": e.mean(), "LoA_low": e.mean() - 1.96 * e.std(ddof=1), "LoA_high": e.mean() + 1.96 * e.std(ddof=1)}


def summarise(pred: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``pred``: participant, window_id, focus, and pred_<rate> / pred_median columns."""
    names = [str(r) for r in cfg["rates"]] + ["median"]
    per = pd.DataFrame([{"participant": pid, "rate": n, "windows": len(g), **metrics(g.focus, g[f"pred_{n}"])}
                        for pid, g in pred.groupby("participant") for n in names])
    groups = [g for _, g in pred.groupby("participant")]
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(0, len(groups), (cfg["bootstrap"]["n"], len(groups)))     # resample participants
    cnt = np.array([len(g) for g in groups])
    ae = {n: np.array([np.abs(g[f"pred_{n}"] - g.focus).sum() for g in groups]) for n in names}
    se = {n: np.array([((g[f"pred_{n}"] - g.focus) ** 2).sum() for g in groups]) for n in names}
    ref = str(cfg["rates"][0])
    rows = []
    for n in names:
        m = metrics(pred.focus, pred[f"pred_{n}"])
        mae_b = ae[n][draws].sum(1) / cnt[draws].sum(1)
        rmse_b = np.sqrt(se[n][draws].sum(1) / cnt[draws].sum(1))
        d_b = mae_b - ae[ref][draws].sum(1) / cnt[draws].sum(1)
        q = per[per.rate == n]
        for k, b in (("MAE", mae_b), ("RMSE", rmse_b), ("dMAE_vs_160", d_b)):
            m[f"{k}_ci_low"], m[f"{k}_ci_high"] = np.percentile(b, [2.5, 97.5])
        m["dMAE_vs_160"] = m["MAE"] - np.abs(pred[f"pred_{ref}"] - pred.focus).mean()
        m["mean_abs_pred_change_vs_160"] = np.abs(pred[f"pred_{n}"] - pred[f"pred_{ref}"]).mean()
        m["participant_MAE_mean"], m["participant_MAE_sd"] = q.MAE.mean(), q.MAE.std()
        m["within_participant_Pearson_median"] = q.Pearson.median()
        rows.append({"rate": n, "windows": len(pred), "participants": len(groups), **m})
    return pd.DataFrame(rows), per


def figures(pred, per, table, history, cfg, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rates = [str(r) for r in cfg["rates"]]

    def save(fig, name):
        fig.tight_layout(); fig.savefig(out / name, dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(history.epoch, history.train_loss, label="train"); ax[0].plot(history.epoch, history.val_loss, label="validation")
    ax[0].set(xlabel="epoch", ylabel="Huber loss"); ax[0].legend()
    ax[1].plot(history.epoch, history.val_mae); ax[1].set(xlabel="epoch", ylabel="validation MAE")
    save(fig, "fig1_training_curves.png")

    fig, ax = plt.subplots(2, 2, figsize=(8, 8), sharex=True, sharey=True)
    for a, r in zip(ax.flat, rates):
        a.hexbin(pred.focus, pred[f"pred_{r}"], gridsize=40, extent=(0, 100, 0, 100), bins="log")
        a.plot([0, 100], [0, 100], "k--", lw=1); a.set(title=f"{r} Hz", xlabel="formula Focus", ylabel="predicted")
    save(fig, "fig2_actual_vs_predicted.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    for r in rates:
        ax.hist(pred[f"pred_{r}"] - pred.focus, bins=np.arange(-80, 81, 4), histtype="step", label=f"{r} Hz")
    ax.set(xlabel="prediction error (Focus points)", ylabel="windows"); ax.legend()
    save(fig, "fig3_error_distribution.png")

    wide = per.pivot(index="participant", columns="rate", values="MAE").sort_values(rates[0])
    fig, ax = plt.subplots(figsize=(10, 4))
    for n in rates + ["median"]:
        ax.plot(wide.index, wide[n], "o-", ms=4, label="train-median baseline" if n == "median" else f"{n} Hz")
    ax.tick_params(axis="x", rotation=90); ax.set(ylabel="MAE"); ax.legend()
    save(fig, "fig4_per_participant_mae.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([wide[r] - wide[rates[0]] for r in rates[1:]], tick_labels=[f"{r} Hz" for r in rates[1:]])
    ax.axhline(0, color="k", lw=1); ax.set(ylabel="participant MAE minus MAE at 160 Hz")
    save(fig, "fig5_mae_difference_vs_160.png")

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    for a, m in zip(ax, ("MAE", "RMSE", "bias")):
        t = table.set_index("rate")
        names = rates + (["median"] if m != "bias" else [])
        a.bar(names, t.loc[names, m]); a.set_title(m)
    save(fig, "fig6_cross_rate_summary.png")

    fig, ax = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for a, r in zip(ax.flat, rates):
        p = pred[f"pred_{r}"]; e = p - pred.focus
        a.hexbin((p + pred.focus) / 2, e, gridsize=40, bins="log")
        for v in (e.mean(), e.mean() - 1.96 * e.std(), e.mean() + 1.96 * e.std()):
            a.axhline(v, color="k", lw=1)
        a.set(title=f"{r} Hz", xlabel="mean of formula and prediction", ylabel="prediction − formula")
    save(fig, "fig7_bland_altman.png")
