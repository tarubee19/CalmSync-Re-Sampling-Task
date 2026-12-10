"""Phase 3 report figures (static PNG, 150 dpi). Every figure is drawn from the CSVs that the
analysis step writes, so it can be redrawn without re-running the experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import features

RATE_COLORS = {242: "#257de0", 128: "#f47230", 100: "#00b894", 80: "#d28e05"}
TRACK_COLORS = {"A": "#257de0", "B": "#f47230"}
CLASS_COLORS = {"stable": "#0aac23", "changed": "#fbb315", "degraded": "#dc3c3d", "unavailable": "#d9d9d9"}
CLASS_LABEL = {"stable": "S", "changed": "C", "degraded": "D", "unavailable": "–"}
STATUS_COLORS = {"ok": "#0aac23", "attenuated_near_nyquist": "#fbb315", "bandwidth_reduced": "#fbb315",
                 "level_mapping_differs": "#f18a59", "unavailable_above_nyquist": "#d9d9d9",
                 "not_defined_in_track": "#efefef", "unavailable_no_post_task_rest": "#bdbdbd"}
STATUS_LABEL = {"ok": "ok", "attenuated_near_nyquist": "att", "bandwidth_reduced": "bw",
                "level_mapping_differs": "lvl", "unavailable_above_nyquist": "n/a",
                "not_defined_in_track": "n/d", "unavailable_no_post_task_rest": "rest"}
TEXT, GRID = "#191919", "#e5e5e5"
SET_TITLE = {"primary": "eyes closed + tasks", "eyes_open": "eyes open"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def feat_order() -> list[str]:
    return [f[0] for f in features.FEATURES] + list(features.SESSION_LEVEL_UNAVAILABLE)


def _grid(ax, mat: pd.DataFrame, colors: dict, labels: dict, title: str):
    from matplotlib.patches import Rectangle
    for i, f in enumerate(mat.index):
        for j, c in enumerate(mat.columns):
            v = mat.loc[f, c]
            v = v if isinstance(v, str) else "unavailable"
            ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, color=colors.get(v, "#ffffff"), lw=0))
            ax.text(j + 0.5, i + 0.5, labels.get(v, v), ha="center", va="center", fontsize=7,
                    color="#0b0b0b")
    ax.set_xlim(0, len(mat.columns))
    ax.set_ylim(len(mat.index), 0)
    ax.set_xticks(np.arange(len(mat.columns)) + 0.5, [f"{c} Hz" for c in mat.columns])
    ax.set_yticks(np.arange(len(mat.index)) + 0.5, mat.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, loc="left")


def availability_figure(av: pd.DataFrame, out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 11), sharey=True)
    for ax, tr in zip(axes, ("A", "B")):
        m = av[av.track == tr].pivot(index="feature", columns="fs", values="status")
        m = m.reindex(feat_order())[sorted(m.columns, reverse=True)]
        _grid(ax, m, STATUS_COLORS, STATUS_LABEL, f"Track {tr}")
    fig.text(0.01, -0.02, "ok = computed as defined · att = needed frequencies between 0.8×Nyquist and "
             "Nyquist (attenuated) · bw = time-domain input bandwidth reduced · lvl = Haar levels cover "
             "different frequencies\nn/a = above Nyquist, not computed · n/d = not defined in Track B · "
             "rest = needs post-task rest, absent in ds004148", fontsize=7.5, color="#666666")
    fig.suptitle("Feature availability by sampling rate (rule-based, decided before any data)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig01_feature_availability.png")
    plt.close(fig)


def class_figure(stab: pd.DataFrame, out: Path, analysis_set: str, name: str):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 11), sharey=True)
    s = stab[stab.analysis_set == analysis_set]
    for ax, tr in zip(axes, ("A", "B")):
        m = s[s.track == tr].pivot(index="feature", columns="fs", values="class")
        m = m.reindex(feat_order())[sorted(m.columns, reverse=True)]
        _grid(ax, m, CLASS_COLORS, CLASS_LABEL, f"Track {tr}")
        nt = s[(s.track == tr)].set_index(["feature", "fs"]).get("near_threshold")
        if nt is not None:
            cols = list(m.columns)
            for (f, fs), v in nt.items():
                if isinstance(v, str) and v and f in m.index:
                    ax.plot(cols.index(fs) + 0.85, list(m.index).index(f) + 0.25, marker="*",
                            ms=4, color="#191919", lw=0)
    fig.text(0.01, -0.02, "S = stable · C = changed (systematic bias and/or moderate precision) · "
             "D = degraded · – = unavailable.  ★ = a criterion's 95 % participant-bootstrap interval "
             "crosses its threshold.\nReference: same windows at 500 Hz. Criteria fixed before results "
             "(docs/phase3_analysis_plan.md).", fontsize=7.5, color="#666666")
    n = s.get("n_recordings", pd.Series(dtype=float)).max()
    np_ = s.get("n_participants", pd.Series(dtype=float)).max()
    nn = f" ({int(n)} recordings, {int(np_)} participants)" if pd.notna(n) else ""
    fig.suptitle(f"Feature stability vs 500 Hz: {SET_TITLE.get(analysis_set, analysis_set)}{nn}", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / name)
    plt.close(fig)


def agreement_figure(summ: pd.DataFrame, out: Path):
    """Recording-level CCC and window-level r per feature, lines across rates."""
    plt = _plt()
    s = summ[(summ.analysis_set == "primary") & (summ["class"] != "unavailable")]
    feats = [f for f in feat_order() if f in set(s.feature)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex="col")
    for col, tr in enumerate(("A", "B")):
        for row, (metric, lab, lo) in enumerate((("ccc", "Lin's CCC, recording means", 0.0),
                                                 ("r_win_median", "median within-recording r, windows", 0.0))):
            ax = axes[row, col]
            for fs, c in RATE_COLORS.items():
                g = s[(s.track == tr) & (s.fs == fs)].set_index("feature").reindex(feats)
                y = np.arange(len(feats))
                ax.plot(g[metric].clip(lower=lo), y, "o", color=c, ms=4.5, label=f"{fs} Hz",
                        markeredgecolor="white", markeredgewidth=0.6)
            for t, ls in ((0.95, "-"), (0.90, "--"), (0.75, ":")):
                ax.axvline(t, color="#999999", lw=0.7, ls=ls)
            ax.set_yticks(np.arange(len(feats)), feats, fontsize=7)
            ax.set_ylim(len(feats) - 0.5, -0.5)
            ax.set_xlim(lo, 1.005)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_title(f"Track {tr}: {lab}", fontsize=9, loc="left")
    axes[0, 0].legend(ncol=4, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Agreement with 500 Hz, eyes closed + tasks (values below 0 drawn at 0). Lines: 0.95, 0.90, 0.75",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig04_agreement_by_rate.png")
    plt.close(fig)


def bias_figure(summ: pd.DataFrame, out: Path):
    """Bias: relative change (%) for positive features; standardised bias for the others."""
    plt = _plt()
    s = summ[(summ.analysis_set == "primary") & (summ["class"] != "unavailable")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 1]})
    for col, tr in enumerate(("A", "B")):
        t = s[s.track == tr]
        rel = [f for f in feat_order() if f in set(t[t.rel_change_pct.notna()].feature)]
        oth = [f for f in feat_order() if f in set(t.feature) and f not in rel]
        for ax, feats, metric, lab in ((axes[0, col], rel, "rel_change_pct", "relative change of recording means (%)"),
                                       (axes[1, col], oth, "bias", "mean difference (feature units)")):
            for fs, c in RATE_COLORS.items():
                g = t[t.fs == fs].set_index("feature").reindex(feats)
                ax.plot(g[metric], np.arange(len(feats)), "o", color=c, ms=4.5, label=f"{fs} Hz",
                        markeredgecolor="white", markeredgewidth=0.6)
            ax.axvline(0, color="#666666", lw=0.8)
            if metric == "rel_change_pct":
                ax.axvspan(-5, 5, color="#efefef", lw=0)
                ax.set_xscale("symlog", linthresh=10)
            ax.set_yticks(np.arange(len(feats)), feats, fontsize=7)
            ax.set_ylim(len(feats) - 0.5, -0.5)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_title(f"Track {tr}: {lab}", fontsize=9, loc="left")
    axes[0, 0].legend(ncol=4, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Systematic difference from 500 Hz, eyes closed + tasks (grey band: ±5 %; symlog axis beyond ±10 %)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig05_bias_by_feature.png")
    plt.close(fig)


def mae_figure(summ: pd.DataFrame, out: Path, tracks=("A", "B")):
    """MAE normalised by between-recording SD (analysis scale)."""
    plt = _plt()
    s = summ[(summ.analysis_set == "primary") & (summ["class"] != "unavailable")].copy()
    s["mae_sd"] = s["mae"] / s["ref_sd_between"]
    fig, axes = plt.subplots(1, len(tracks), figsize=(12 if len(tracks) == 2 else 7, 8), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, tr in zip(axes, tracks):
        t = s[s.track == tr]
        feats = [f for f in feat_order() if f in set(t.feature)]
        for fs, c in RATE_COLORS.items():
            g = t[t.fs == fs].set_index("feature").reindex(feats)
            ax.plot(g.mae_sd, np.arange(len(feats)), "o", color=c, ms=4.5, label=f"{fs} Hz",
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(0.2, color="#999999", lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_yticks(np.arange(len(feats)), feats, fontsize=7)
        ax.set_ylim(len(feats) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_title(f"Track {tr}", fontsize=9, loc="left")
        ax.set_xlabel("MAE / between-recording SD at 500 Hz")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("Mean absolute error of recording means relative to between-recording spread, eyes closed + tasks "
                 "(ln values for ratio-scale features; dashed: 0.2)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig06_mae_by_feature.png")
    plt.close(fig)


def bland_altman_figure(rec: pd.DataFrame, summ: pd.DataFrame, out: Path, track: str, feats: list[str],
                        name: str):
    plt = _plt()
    r = rec[(rec.analysis_set == "primary") & (rec.track == track)]
    feats = [f for f in feats if f in set(r.feature)]
    if not feats:
        return
    rates = sorted(RATE_COLORS, reverse=True)
    fig, axes = plt.subplots(len(feats), len(rates), figsize=(11, 2.0 * len(feats) + 0.6), squeeze=False)
    for i, f in enumerate(feats):
        for j, fs in enumerate(rates):
            ax = axes[i, j]
            g = r[(r.feature == f) & (r.fs == fs)]
            if g.empty:
                ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes, color="#666666")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
            else:
                lg = g.scale.iloc[0] == "log"
                a, b = (np.log(g.ref), np.log(g.tgt)) if lg else (g.ref, g.tgt)
                m, d = (a + b) / 2, b - a
                ax.scatter(m, d, s=10, color=RATE_COLORS[fs], edgecolor="white", lw=0.4)
                sm = summ[(summ.analysis_set == "primary") & (summ.track == track) & (summ.fs == fs)
                          & (summ.feature == f)].iloc[0]
                ax.axhline(sm["bias"], color="#191919", lw=0.9)
                for k in ("loa_low", "loa_high"):
                    ax.axhline(sm[k], color="#666666", lw=0.7, ls="--")
                ax.axhline(0, color="#bdbdbd", lw=0.6)
                ax.set_title(f"{f}, {fs} Hz · {sm['class']}", fontsize=7.5, loc="left")
                ax.tick_params(labelsize=6.5)
                if j == 0:
                    ax.set_ylabel("Δ log" if lg else "Δ", fontsize=7)
                if i == len(feats) - 1:
                    ax.set_xlabel("mean (log)" if lg else "mean", fontsize=7)
    fig.suptitle(f"Bland–Altman, Track {track}, eyes closed + tasks: target − 500 Hz per recording "
                 "(solid = bias, dashed = 95 % limits)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / name)
    plt.close(fig)


def participant_figure(part: pd.DataFrame, out: Path, feats: list[str]):
    plt = _plt()
    p = part[(part.analysis_set == "primary") & (part.track == "A")]
    feats = [f for f in feats if f in set(p.feature)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    for ax, metric, lab in ((axes[0], "rec_bias", "bias of recording means per participant"),
                            (axes[1], "r_win_median", "median within-recording r per participant")):
        for k, fs in enumerate(sorted(RATE_COLORS, reverse=True)):
            g = p[p.fs == fs]
            for i, f in enumerate(feats):
                v = g[g.feature == f][metric].to_numpy()
                ax.plot(v, np.full(len(v), i + (k - 1.5) * 0.17), "o", ms=3, color=RATE_COLORS[fs],
                        alpha=0.85, label=f"{fs} Hz" if i == 0 else None, markeredgewidth=0)
        ax.set_yticks(np.arange(len(feats)), feats, fontsize=7.5)
        ax.set_ylim(len(feats) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.axvline(0 if metric == "rec_bias" else 0.9, color="#999999", lw=0.7)
        ax.set_title(f"Track A: {lab}", fontsize=9, loc="left")
    axes[0].set_xlabel("target − 500 Hz (log units for log-scale features)")
    axes[1].set_xlabel("r")
    axes[0].legend(ncol=4, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Participant-level variability (one dot per participant, 10 participants)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig09_participant_variability.png")
    plt.close(fig)


def track_figure(summ: pd.DataFrame, out: Path):
    plt = _plt()
    s = summ[(summ.analysis_set == "primary") & (summ["class"] != "unavailable")]
    a = s[s.track == "A"].set_index(["feature", "fs"])
    b = s[s.track == "B"].set_index(["feature", "fs"])
    j = a.join(b, lsuffix="_A", rsuffix="_B", how="inner").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, m, lab in ((axes[0], "std_bias", "standardised |bias| (|bias| / between SD)"),
                       (axes[1], "r_win_median", "median within-recording r")):
        for fs, c in RATE_COLORS.items():
            g = j[j.fs == fs]
            ax.scatter(g[f"{m}_A"], g[f"{m}_B"], s=18, color=c, edgecolor="white", lw=0.5, label=f"{fs} Hz")
        lo = min(j[f"{m}_A"].min(), j[f"{m}_B"].min())
        hi = max(j[f"{m}_A"].max(), j[f"{m}_B"].max())
        if m == "std_bias":
            lo = max(lo, 1e-4)
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.7)
        ax.set_xlabel(f"Track A: {lab}")
        ax.set_ylabel(f"Track B: {lab}")
        ax.grid(color=GRID, lw=0.5)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Track A vs Track B, same feature and rate (features defined in both tracks; eyes closed + tasks)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig10_track_a_vs_b.png")
    plt.close(fig)


def retest_figure(cmp: pd.DataFrame, out: Path):
    plt = _plt()
    c = cmp[(cmp.group == "eyes_closed_and_tasks") & cmp.ratio_rec.notna()]
    if c.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharex=True)
    for ax, tr in zip(axes, ("A", "B")):
        t = c[c.track == tr]
        feats = [f for f in feat_order() if f in set(t.feature)]
        for fs, col in RATE_COLORS.items():
            g = t[t.fs == fs].set_index("feature").reindex(feats)
            ax.plot(g.ratio_rec.clip(lower=1e-3), np.arange(len(feats)), "o", color=col, ms=4.5,
                    label=f"{fs} Hz", markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(1, color="#191919", lw=0.8)
        ax.axvline(0.25, color="#999999", lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_yticks(np.arange(len(feats)), feats, fontsize=7)
        ax.set_ylim(len(feats) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_title(f"Track {tr}", fontsize=9, loc="left")
        ax.set_xlabel("rate-induced MAE / session-to-session MAE (recording means)")
    axes[0].legend(ncol=4, fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Sampling-rate change vs test–retest variability (sessions 2–3 vs 1, 500 Hz), eyes closed + tasks. "
                 "Left of 1 = smaller than day-to-day change", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig11_test_retest_ratio.png")
    plt.close(fig)


def notch_figure(ne: pd.DataFrame, out: Path):
    plt = _plt()
    s = ne[(ne.group == "eyes_closed_and_tasks") & (ne.fs == 500) & ne.rel_change_pct.notna()]
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, (tr, c) in enumerate(TRACK_COLORS.items()):
        g = s[s.track == tr]
        feats = [f for f in feat_order() if f in set(s.feature)]
        g = g.set_index("feature").reindex(feats)
        ax.plot(g.rel_change_pct, np.arange(len(feats)) + (k - 0.5) * 0.25, "o", color=c, ms=4.5,
                label=f"Track {tr}", markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(np.arange(len(feats)), feats, fontsize=7)
    ax.set_ylim(len(feats) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("relative change of recording means, with notch vs without (%), 500 Hz")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Effect of the additional CalmSync 50 Hz notch (eyes closed + tasks)", loc="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig12_notch_effect.png")
    plt.close(fig)


def peak_figure(cache_psd: dict, peak: pd.DataFrame, out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    if cache_psd:
        f = cache_psd["f"]
        m = (f >= 15) & (f <= 45)
        others = np.median(np.stack(cache_psd["others"]), axis=0)
        ax.semilogy(f[m], others[m], color="#666666", lw=1.6, label="median of sub-01…09 (all conditions)")
        for k, (task, p) in enumerate(cache_psd["sub10"].items()):
            ax.semilogy(f[m], p[m], lw=0.9, color=list(RATE_COLORS.values())[k % 4] if k < 4 else "#ee7fac",
                        label=f"sub-10 {task}")
        ax.axvspan(29, 31, color="#efefef", lw=0)
        ax.set_xlabel("Hz"); ax.set_ylabel("PSD, mean of Fp1/Fp2 (µV²/Hz)")
        ax.legend(fontsize=7, frameon=False)
        ax.set_title("Track A conditioned 500 Hz, Welch 4 s", loc="left", fontsize=9)
    ax = axes[1]
    for k, (is10, g) in enumerate(peak.groupby(peak.subject == "sub-10")):
        ax.scatter(g.peak_hz, g.prominence_db, s=14, color="#dc3c3d" if is10 else "#999999",
                   label="sub-10" if is10 else "other participants", edgecolor="white", lw=0.4)
    ax.axhline(6, color="#666666", lw=0.7, ls="--")
    ax.set_xlabel("frequency of largest PSD value in 26–34 Hz")
    ax.set_ylabel("prominence over flanks (dB)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("Every recording and channel (dashed: 6 dB)", loc="left", fontsize=9)
    fig.suptitle("The ~30 Hz peak", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig13_sub10_peak.png")
    plt.close(fig)


def figures_step(run) -> dict:
    out = run.out / "figures"
    out.mkdir(exist_ok=True)
    p3 = run.cfg["phase3"]
    t = run.data["analysis"]
    summ, rec, part = t["summary"], t["recordings"], t["participants"]
    made = []

    def go(fn, *a):
        try:
            fn(*a)
        except Exception as exc:
            run.error("figures", fn.__name__, exc)

    go(availability_figure, pd.read_csv(run.out / "analysis" / "feature_availability.csv"), out)
    go(class_figure, run.data["stability"], out, "primary", "fig02_stability_eyes_closed_tasks.png")
    go(class_figure, run.data["stability"], out, "eyes_open", "fig03_stability_eyes_open.png")
    go(agreement_figure, summ, out)
    go(bias_figure, summ, out)
    go(mae_figure, summ, out)
    spectral = ["delta", "theta", "alpha", "beta", "high_beta", "gamma", "rel_alpha_avg", "TBR", "FAA"]
    other = ["spectral_entropy_avg", "wavelet_entropy_avg", "rms_avg", "kurtosis_avg",
             "hjorth_complexity_avg", "coh_alpha", "theta_c", "beta_c"]
    for tr in ("A", "B"):
        go(bland_altman_figure, rec, summ, out, tr, spectral, f"fig07{'ab'[tr == 'B']}_bland_altman_spectral_track{tr}.png")
        go(bland_altman_figure, rec, summ, out, tr, other, f"fig08{'ab'[tr == 'B']}_bland_altman_other_track{tr}.png")
    go(participant_figure, part, out, p3["key_features"])
    go(track_figure, summ, out)
    if "retest_cmp" in run.data:
        go(retest_figure, run.data["retest_cmp"], out)
    go(notch_figure, run.data["notch"], out)
    if "peak" in run.data:
        go(peak_figure, run.data.get("peak_psd", {}), run.data["peak"], out)
    made = sorted(p.name for p in out.glob("*.png"))
    return {"figures": len(made)}
