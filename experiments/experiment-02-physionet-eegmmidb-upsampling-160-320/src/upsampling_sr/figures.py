"""Figures for the 160 Hz vs upsampled 320 Hz comparison (each figure shows something different)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from . import metrics

C160, C320, NEUTRAL = "#2a6f97", "#d1495b", "#6b7280"
CLS = {"stable": "#2a9d8f", "changed": "#e9a23b", "degraded": "#d1495b", "unavailable": "#9ca3af"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig01_values(wide, rec, cfg, out: Path):
    """Recording-mean 160 Hz value against 320 Hz value for the key features (identity line dashed)."""
    feats = [f for f in cfg["key_features"] if f in set(rec.feature)]
    n = len(feats); cols = 6; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    for ax, f in zip(axs.ravel(), feats):
        t = metrics.recording_table(wide, f)
        log = f in cfg["log_scale_features"] and (t[["ref", "tgt"]] > 0).all().all()
        cls = rec.set_index("feature").loc[f, "class"]
        ax.scatter(t.ref, t.tgt, s=8, color=CLS.get(cls, NEUTRAL), alpha=.8)
        lo, hi = min(t.ref.min(), t.tgt.min()), max(t.ref.max(), t.tgt.max())
        ax.plot([lo, hi], [lo, hi], "--", color="k", lw=.7)
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
            for a in (ax.xaxis, ax.yaxis):
                a.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f, fontsize=8); ax.tick_params(labelsize=6)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.supxlabel("160 Hz native (recording mean)"); fig.supylabel("320 Hz upsampled (recording mean)")
    _save(fig, out / "fig01_values_160_vs_320.png")


def fig02_pct_change(rec, cfg, out: Path):
    """Mean and median paired % change (relative-change features) with recording-level spread."""
    r = rec[rec.mean_pct_change.notna()].sort_values("mean_pct_change")
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(r) + 1.5))
    y = np.arange(len(r))
    ax.barh(y, r.mean_pct_change, color=[CLS.get(c, NEUTRAL) for c in r["class"]], height=.6)
    ax.scatter(r.median_pct_change, y, color="k", s=10, zorder=3, label="median")
    ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(y, r.feature, fontsize=7); ax.set_xlabel("320 Hz relative to 160 Hz (% change, recording level)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", color="k", ls="", ms=4, label="median")] +
              [plt.Rectangle((0, 0), 1, 1, color=v, label=k) for k, v in CLS.items() if k != "unavailable"],
              fontsize=7, loc="lower right")
    ax.set_title("Percentage change (features where a % is meaningful)")
    _save(fig, out / "fig02_percent_change.png")


def fig03_mae(rec, out: Path):
    """MAE in each feature's own unit. Normalised by the 160 Hz between-recording SD so features share an axis."""
    r = rec[rec.mae_raw.notna()].sort_values("mae_raw")
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(r) + 1.5))
    ax.barh(np.arange(len(r)), r.mae_raw, color=[CLS.get(c, NEUTRAL) for c in r["class"]], height=.6)
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_yticks(np.arange(len(r)), r.feature, fontsize=7)
    ax.set_xlabel("MAE of recording means, raw feature units (symlog axis; units differ between features)")
    ax.set_title("Mean absolute error, 160 Hz vs 320 Hz")
    _save(fig, out / "fig03_mae.png")


def fig04_correlation(rec, cfg, out: Path):
    """Pearson and Spearman at recording level and median within-recording window r, with bootstrap CI."""
    r = rec[rec.pearson_rec.notna()].sort_values("pearson_rec")
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(r) + 1.5))
    y = np.arange(len(r))
    ax.scatter(r.pearson_rec, y, color=C160, s=14, label="Pearson (recordings)")
    ax.scatter(r.spearman_rec, y, color=C320, s=14, marker="s", label="Spearman (recordings)")
    ax.scatter(r.median_r_within_recording, y, color="k", s=14, marker="^", label="median r within recording (windows)")
    for t in (0.90, 0.95):
        ax.axvline(t, color=NEUTRAL, ls=":", lw=.8)
    ax.set_yticks(y, r.feature, fontsize=7)
    lo = np.nanmin([r.pearson_rec.min(), r.spearman_rec.min(), r.median_r_within_recording.min()])
    ax.set_xlim(min(lo - .01, .9), 1.002)
    ax.set_xlabel("correlation (dotted lines: 0.90 and 0.95)"); ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Agreement of ranking and size across recordings")
    _save(fig, out / "fig04_correlation.png")


def fig05_bland_altman(wide, cfg, out: Path):
    feats = cfg["bland_altman_features"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 6))
    for ax, f in zip(axs.ravel(), feats):
        t = metrics.recording_table(wide, f)
        log = f in cfg["log_scale_features"]
        ba = metrics.bland_altman(t.ref.to_numpy(), t.tgt.to_numpy(), log)
        ax.scatter(ba["mean"], ba["diff"], s=10, color=C160, alpha=.8)
        for v, ls in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
            ax.axhline(v, color=C320, ls=ls, lw=1)
        ax.axhline(0, color="k", lw=.5)
        ax.set_title(f"{f} ({'ln scale' if log else 'raw'}): bias {ba['bias']:.3g}", fontsize=8)
        ax.set_xlabel("mean of 160 and 320 Hz values"); ax.set_ylabel("320 Hz minus 160 Hz")
    fig.suptitle("Bland-Altman, recording means (solid: bias, dashed: 95 % limits of agreement)")
    _save(fig, out / "fig05_bland_altman.png")


def fig06_participants(wide, cfg, out: Path):
    feats = [f for f in cfg["key_features"] if f in cfg["relative_change_features"]][:12]
    pv = metrics.participant_variation(wide, feats, set(cfg["relative_change_features"]))
    pv = pv[pv.kind == "pct_change"]
    order = [f for f in feats if f in set(pv.feature)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([pv[pv.feature == f].value for f in order], vert=True, showfliers=True,
               flierprops={"markersize": 2}, medianprops={"color": C320})
    ax.set_xticks(range(1, len(order) + 1), order, rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=.7)
    ax.set_ylabel("per-participant mean % change (320 vs 160 Hz)")
    ax.set_title("Participant-level variation of the change")
    _save(fig, out / "fig06_participant_variation.png")


def fig07_hjorth_wavelet(wide, wf, cfg, out: Path):
    """Detailed plots for the two features whose definition interacts with the sampling rate."""
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
    for row, f in enumerate(["hjorth_complexity_avg", "wavelet_entropy_avg"]):
        t = metrics.recording_table(wide, f)
        ax = axs[row, 0]
        ax.scatter(t.ref, t.tgt, s=12, color=C160)
        lo, hi = min(t.ref.min(), t.tgt.min()), max(t.ref.max(), t.tgt.max())
        ax.plot([lo, hi], [lo, hi], "--", color="k", lw=.7); ax.set_xlabel("160 Hz"); ax.set_ylabel("320 Hz")
        ax.set_title(f"{f}: recording means")
        ba = metrics.bland_altman(t.ref.to_numpy(), t.tgt.to_numpy(), False)
        ax = axs[row, 1]
        ax.scatter(ba["mean"], ba["diff"], s=12, color=C160)
        for v, ls in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
            ax.axhline(v, color=C320, ls=ls, lw=1)
        ax.set_xlabel("mean"); ax.set_ylabel("320 minus 160"); ax.set_title("Bland-Altman (raw scale)")
        ax = axs[row, 2]
        ax.hist(wide[f"{f}_320"] - wide[f"{f}_160"], bins=40, color=C320, alpha=.85)
        ax.set_xlabel("window-level difference (320 minus 160)"); ax.set_ylabel("windows")
        ax.set_title("Window-level differences")
    fig.suptitle("Hjorth complexity and Haar wavelet entropy in detail")
    _save(fig, out / "fig07_hjorth_wavelet_detail.png")


def fig08_wavelet_levels(wf, cfg, out: Path):
    """Relative energy in each Haar coefficient set at 160 and 320 Hz (mean over windows), with physical ranges."""
    sets = ["A4", "D4", "D3", "D2", "D1"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = .38
    for k, (fs, col) in enumerate(((160, C160), (320, C320))):
        v = [wf[wf.fs == fs][f"diag_we_{s}"].mean() for s in sets]
        ax.bar(np.arange(5) + (k - .5) * w, v, w, color=col, label=f"{fs} Hz")
    from . import preprocess as pp
    lab = []
    for s in sets:
        r160 = next(r for r in pp.haar_levels(160) if r["set"] == s)
        r320 = next(r for r in pp.haar_levels(320) if r["set"] == s)
        lab.append(f"{s}\n{r160['low_hz']:g}-{r160['high_hz']:g} Hz | {r320['low_hz']:g}-{r320['high_hz']:g} Hz")
    ax.set_xticks(range(5), lab, fontsize=7)
    ax.set_ylabel("share of window energy"); ax.legend()
    ax.set_title("Haar coefficient sets: nominal physical ranges (160 Hz | 320 Hz) and measured energy share")
    _save(fig, out / "fig08_haar_levels.png")


def make_all(wide, wf, rec, win, cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rec = rec.copy()
    fig01_values(wide, rec, cfg, out); fig02_pct_change(rec, cfg, out); fig03_mae(rec, out)
    fig04_correlation(rec, cfg, out); fig05_bland_altman(wide, cfg, out); fig06_participants(wide, cfg, out)
    fig07_hjorth_wavelet(wide, wf, cfg, out); fig08_wavelet_levels(wf, cfg, out)
