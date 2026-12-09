"""Phase 4: final validation of the Phase 3 outputs and the final feature comparison tables.

Phase 4 runs no new experiment. It reads one completed Phase 3 run folder and
  1. re-derives every reported statistic, class, count and availability status with code that
     is independent of the Phase 3 implementation, and checks the documents against the CSVs;
  2. runs small synthetic mechanism checks that test the explanations given for the features that
     change (Hjorth complexity, wavelet entropy, gamma / βc near Nyquist);
  3. builds the final feature comparison tables (one row per CalmSync feature and track).

Usage: python -m calmsync_sr.phase4 <project root> [phase3 run id]
Outputs: experiments/experiment-01-openeuro-ds004148-feature-analysis/ (results/, figures/).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

FS_REF = 500
RATES = [242, 128, 100, 80]
SETS_MAIN = ("primary", "eyes_open")

# ---------------------------------------------------------------------------
# CalmSync feature catalogue (formula reference, section 2) — written independently of features.py
# ---------------------------------------------------------------------------

CATALOGUE = [
    # key, CalmSync name, formula, Track A max frequency (Hz) or kind, Track B note, unit
    ("delta", "δ power (avg_δ)", "Welch band power 0.5–4 Hz, mean of Fp1/Fp2", 4, "same", "µV²"),
    ("theta", "θ power (avg_θ)", "band power 4–8 Hz, mean of Fp1/Fp2", 8, "same", "µV²"),
    ("alpha", "α power (avg_α)", "band power 8–13 Hz, mean of Fp1/Fp2", 13, "same", "µV²"),
    ("beta", "β power (avg_β)", "band power 13–30 Hz, mean of Fp1/Fp2", 30, "same", "µV²"),
    ("low_beta", "low β power", "band power 13–20 Hz, mean of Fp1/Fp2", 20, "same", "µV²"),
    ("high_beta", "high β power", "band power 20–30 Hz, mean of Fp1/Fp2", 30, "same", "µV²"),
    ("gamma", "γ power (avg_γ)", "band power 30–45 Hz, mean of Fp1/Fp2", 45, "not defined (above 30 Hz)", "µV²"),
    ("rel_delta", "rel_delta", "δ / total 0.5–45 Hz power, per channel then averaged", 45,
     "substitute: total = 0.5–30 Hz", "ratio"),
    ("rel_theta", "rel_theta", "θ / total 0.5–45 Hz power, per channel then averaged", 45,
     "substitute: total = 0.5–30 Hz", "ratio"),
    ("rel_alpha_avg", "rel_alpha_avg", "α / (δ+θ+α+β_low+β_high+γ), per channel then averaged", 45,
     "substitute: total = 0.5–30 Hz (no γ)", "ratio"),
    ("EI", "EI, engagement index", "β / (α + θ), avg powers", 30, "same", "ratio"),
    ("TBR", "TBR, theta/beta ratio", "θ / β", 30, "same", "ratio"),
    ("arousal", "Arousal", "β / θ = 1/TBR", 30, "same", "ratio"),
    ("MWI", "MWI, mind-wandering index", "rel_θ / rel_α (delta in the total)", 45,
     "substitute: relative powers on 0.5–30 Hz total", "ratio"),
    ("fatigue", "Fatigue ratio", "(θ + α) / β", 30, "same", "ratio"),
    ("alpha_share", "Alpha share", "α / (θ + α + β)", 30, "same", "ratio"),
    ("theta_alpha", "Theta/alpha", "θ / α (avg absolute)", 13, "same", "ratio"),
    ("low_high_beta", "Low/high beta", "β 13–20 / β 20–30", 30, "same", "ratio"),
    ("high_beta_share", "High-beta share", "β 20–30 / total 0.5–45 Hz", 45,
     "substitute: total = 0.5–30 Hz", "ratio"),
    ("stress_index", "Stress index", "β / α", 30, "same", "ratio"),
    ("FAA", "FAA, frontal alpha asymmetry", "ln α(Fp2) − ln α(Fp1)", 13, "same", "ln units"),
    ("spectral_entropy_fp1", "Spectral entropy (Fp1)",
     "Shannon entropy of normalised PSD ≤ 45 Hz / log2(#bins), Fp1", 45,
     "substitute: bins 0.5–30 Hz", "0–1"),
    ("spectral_entropy_avg", "Spectral entropy (avg)", "same, mean of Fp1/Fp2", 45,
     "substitute: bins 0.5–30 Hz", "0–1"),
    ("wavelet_entropy_fp1", "Wavelet entropy (Fp1)",
     "Haar wavelet, 4 levels; entropy of energy over A4, D4…D1 / log2(5), Fp1", "haar",
     "substitute: entropy of PSD energy in fixed bands 0.5–4, 4–8, 8–16, 16–30 Hz", "0–1"),
    ("wavelet_entropy_avg", "Wavelet entropy (avg)", "same, mean of Fp1/Fp2", "haar",
     "substitute: fixed-band energy entropy (as above)", "0–1"),
    ("rms_avg", "RMS (rms_avg)", "√mean(x²) per channel, averaged", "signal",
     "same formula on 0.5–30 Hz signal", "µV"),
    ("kurtosis_avg", "Kurtosis (kurtosis_avg)", "excess 4th standardised moment, mean of Fp1/Fp2",
     "signal", "same formula on 0.5–30 Hz signal", "unitless"),
    ("kurtosis_fp1", "Kurtosis (kurtosis_fp1)", "same, Fp1 only", "signal",
     "same formula on 0.5–30 Hz signal", "unitless"),
    ("hjorth_complexity_avg", "Hjorth complexity (hjorth_complexity_avg)",
     "mobility(dx)/mobility(x), mobility = √(var(dx)/var(x)); dx = first difference", "signal",
     "same formula on 0.5–30 Hz signal", "unitless"),
    ("coh_theta", "Coherence θ (coh_theta)", "magnitude-squared coherence Fp1–Fp2, mean over 4–8 Hz", 8,
     "same", "0–1"),
    ("coh_alpha", "Coherence α (coh_alpha)", "same, 8–13 Hz", 13, "same", "0–1"),
    ("coh_beta", "Coherence β (coh_beta)", "same, 13–30 Hz", 30, "same", "0–1"),
    ("theta_c", "θc, corrected theta", "ln θ − 0.595·ln δ", 8, "same", "ln units"),
    ("beta_c", "βc, corrected beta", "ln β − 0.120·ln δ − 0.713·(ln γ − 0.099·ln δ)", 45,
     "not defined (needs γ)", "ln units"),
    ("res_theta", "res_theta", "θ power during post-session rest", "rest", "same", "µV²"),
    ("rTR_theta", "rTR_theta", "θ_post / θ_baseline", "rest", "same", "ratio"),
    ("rTR_alpha", "rTR_alpha", "α_post / α_baseline", "rest", "same", "ratio"),
]
PER_WINDOW = [c[0] for c in CATALOGUE if c[3] != "rest"]
REST = [c[0] for c in CATALOGUE if c[3] == "rest"]
LOG_FEATURES = {"delta", "theta", "alpha", "beta", "low_beta", "high_beta", "gamma", "rel_delta", "rel_theta",
                "rel_alpha_avg", "EI", "TBR", "arousal", "MWI", "fatigue", "alpha_share", "theta_alpha",
                "low_high_beta", "high_beta_share", "stress_index", "rms_avg", "hjorth_complexity_avg"}
REL_FEATURES = LOG_FEATURES | {"spectral_entropy_fp1", "spectral_entropy_avg", "wavelet_entropy_fp1",
                               "wavelet_entropy_avg", "coh_theta", "coh_alpha", "coh_beta"}
CRIT = {"stable": dict(r=0.95, rho=0.95, rwin=0.90, sb=0.20, rel=0.05), "degraded": dict(r=0.90, rho=0.90, rwin=0.75)}


def expected_availability(feature: str, track: str, fs: int) -> str:
    """Rule restated from first principles: anti-alias passband flat to 0.8 × Nyquist; Track A
    signal bandwidth 45 Hz (Butterworth low-pass), Track B 30 Hz (FIR, stop 32 Hz)."""
    kind = {c[0]: c[3] for c in CATALOGUE}[feature]
    if kind == "rest":
        return "unavailable_no_post_task_rest"
    if track == "B" and feature in ("gamma", "beta_c"):
        return "not_defined_in_track"
    ny = fs / 2
    edge = ny if fs == FS_REF else 0.8 * ny
    if kind == "haar":
        return "level_mapping_differs" if track == "A" else ("ok" if edge >= 30 else "attenuated_near_nyquist")
    if kind == "signal":
        bw = 45 if track == "A" else 32
        return "bandwidth_reduced" if edge < bw else "ok"
    hi = min(kind, 30) if track == "B" else kind
    if hi >= ny:
        return "unavailable_above_nyquist"
    return "attenuated_near_nyquist" if hi > edge else "ok"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(run_dir: Path) -> dict:
    a = run_dir / "analysis"
    d = {"summary": pd.read_csv(a / "feature_comparison_all_sets.csv"),
         "recordings": pd.read_csv(a / "recording_level_values.csv.gz"),
         "availability": pd.read_csv(a / "feature_availability.csv"),
         "stability": pd.read_csv(a / "feature_stability_availability.csv"),
         "sensitivity": pd.read_csv(a / "sensitivity_class_changes.csv"),
         "by_condition": pd.read_csv(a / "feature_comparison_by_condition.csv"),
         "participants": pd.read_csv(a / "participant_summary.csv"),
         "retest_cmp": pd.read_csv(a / "retest_comparison.csv"),
         "retest": pd.read_csv(a / "retest_differences.csv"),
         "notch": pd.read_csv(a / "notch_effect.csv"),
         "peak": pd.read_csv(run_dir / "sub10_peak" / "peak_by_recording.csv"),
         "retest_qc": pd.read_csv(run_dir / "retest" / "retest_qc_decisions.csv"),
         "retest_verify": pd.read_csv(run_dir / "retest" / "retest_verify.csv"),
         "report": (run_dir / "phase3_report.md").read_text(encoding="utf-8")}
    d["status"] = json.loads((run_dir / "environment.json").read_text()) if (run_dir / "environment.json").exists() else {}
    return d


# ---------------------------------------------------------------------------
# Independent recomputation
# ---------------------------------------------------------------------------

def recompute_cell(g: pd.DataFrame, feature: str) -> dict:
    ref, tgt = g["ref"].to_numpy(float), g["tgt"].to_numpy(float)
    lg = feature in LOG_FEATURES
    a, b = (np.log(ref), np.log(tgt)) if lg else (ref, tgt)
    d = b - a
    sd = d.std(ddof=1)
    out = {"n_recordings": len(g), "n_participants": g["participant"].nunique(), "n_windows": int(g["n_windows"].sum()),
           "bias": d.mean(), "mae": np.abs(d).mean(), "loa_low": d.mean() - 1.96 * sd, "loa_high": d.mean() + 1.96 * sd,
           "pearson": stats.pearsonr(a, b)[0], "spearman": stats.spearmanr(ref, tgt)[0],
           "std_bias": abs(d.mean()) / a.std(ddof=1), "r_win_median": np.nanmedian(g["r_win"]),
           "bias_raw": (tgt - ref).mean(), "mae_raw": np.abs(tgt - ref).mean()}
    if feature in REL_FEATURES and (ref > 0).all() and (tgt > 0).all():
        out["rel_change_pct"] = 100 * (np.exp(np.log(tgt / ref).mean()) - 1)
    out["rel_bias"] = abs(np.expm1(out["bias"])) if lg else None
    return out


def classify(r, rho, rwin, sb, rel) -> str:
    s, g = CRIT["stable"], CRIT["degraded"]
    bad = lambda v, t: not np.isfinite(v) or v < t  # noqa: E731
    if bad(r, g["r"]) or bad(rho, g["rho"]) or bad(rwin, g["rwin"]):
        return "degraded"
    if (not bad(r, s["r"]) and not bad(rho, s["rho"]) and not bad(rwin, s["rwin"]) and sb < s["sb"]
            and (rel is None or rel < s["rel"])):
        return "stable"
    return "changed"


def _check(rows, cid, area, ok, detail):
    rows.append({"check": cid, "area": area, "result": "PASS" if ok else "FAIL", "detail": detail})


def validate(d: dict) -> pd.DataFrame:
    rows: list[dict] = []
    s, rec = d["summary"], d["recordings"]

    # 1. Rates and reference
    fs_set = sorted(s.fs.unique().tolist())
    _check(rows, "V01", "rates", fs_set == sorted(RATES), f"target rates in comparison tables: {fs_set}; reference 500 Hz")
    av_fs = sorted(d["availability"].fs.unique().tolist())
    _check(rows, "V02", "rates", av_fs == sorted(RATES + [FS_REF]), f"availability table rates: {av_fs}")

    # 2. Availability, re-derived from first principles
    av = d["availability"]
    mism = [(r.feature, r.track, r.fs, r.status, expected_availability(r.feature, r.track, r.fs))
            for r in av.itertuples() if r.status != expected_availability(r.feature, r.track, r.fs)]
    _check(rows, "V03", "availability", not mism and len(av) == 2 * 5 * len(CATALOGUE),
           f"{len(av)} feature x track x rate statuses; mismatches: {mism[:5]}")
    feats = set(av.feature)
    _check(rows, "V04", "definitions", feats == {c[0] for c in CATALOGUE},
           f"feature set equals the 37-entry CalmSync catalogue (34 per-window, 3 post-rest): {len(feats)}")

    # 3. Unavailable cells carry no numbers
    un = s[s["class"] == "unavailable"]
    numeric = ["bias", "mae", "pearson", "spearman", "rel_change_pct", "r_win_median"]
    _check(rows, "V05", "unavailable", un[numeric].isna().all().all() and len(un) > 0,
           f"{len(un)} unavailable cells, all metric columns empty")
    comp = s[s["class"] != "unavailable"]
    st_ok = all(expected_availability(r.feature, r.track, r.fs) not in
                ("unavailable_above_nyquist", "not_defined_in_track") for r in comp.itertuples())
    _check(rows, "V06", "unavailable", st_ok, "no value computed for a feature whose status is unavailable")
    recu = rec.merge(un[["analysis_set", "track", "fs", "feature"]], how="inner")
    _check(rows, "V07", "unavailable", recu.empty, f"recording-level rows for unavailable cells: {len(recu)}")

    # 4. Recompute statistics from recording-level values
    worst = {}
    n_cells = 0
    cls_mis = []
    for (st, tr, fs, f), g in rec.groupby(["analysis_set", "track", "fs", "feature"]):
        c = recompute_cell(g, f)
        row = s[(s.analysis_set == st) & (s.track == tr) & (s.fs == fs) & (s.feature == f)].iloc[0]
        n_cells += 1
        for k in ("bias", "mae", "loa_low", "loa_high", "pearson", "spearman", "std_bias", "r_win_median",
                  "bias_raw", "mae_raw", "rel_change_pct"):
            if k not in c or pd.isna(row.get(k)):
                continue
            scale = max(1.0, abs(row[k]))
            err = abs(c[k] - row[k]) / scale
            worst[k] = max(worst.get(k, 0), err)
        for k in ("n_recordings", "n_participants", "n_windows"):
            worst[k] = max(worst.get(k, 0), abs(c[k] - row[k]))
        cl = classify(c["pearson"], c["spearman"], c["r_win_median"], c["std_bias"], c["rel_bias"])
        if cl != row["class"]:
            cls_mis.append((st, tr, fs, f, row["class"], cl))
    tol = 1e-5
    bad = {k: v for k, v in worst.items() if v > tol}
    _check(rows, "V08", "statistics", not bad,
           f"{n_cells} cells recomputed from recording means (bias, MAE, LoA, r, ρ, std bias, r_win, % change, counts); "
           f"max discrepancy {max(worst.values()):.2e}")
    _check(rows, "V09", "classification", not cls_mis,
           f"{n_cells} cells re-classified with an independent implementation of the pre-registered rule; "
           f"mismatches: {cls_mis[:5]}")
    # classification from summary columns for every set (incl. sets without recording-level rows)
    mis2 = []
    for _, r in comp.iterrows():
        rel = r.rel_bias_pct / 100 if pd.notna(r.rel_bias_pct) else None
        if classify(r.pearson, r.spearman, r.r_win_median, r.std_bias, rel) != r["class"]:
            mis2.append((r.analysis_set, r.track, r.fs, r.feature))
    _check(rows, "V10", "classification", not mis2,
           f"{len(comp)} computable cells over all 7 analysis sets re-classified from their metrics; mismatches: {mis2[:5]}")

    # 5. Counts
    exp = {"primary": (40, 10, 5699), "eyes_open": (9, 9, 1217), "eyes_open_incl_sub04": (10, 10, 1284),
           "all_windows": (40, 10, 5760), "no_notch": (40, 10, 5699), "without_sub10": (36, 9, None),
           "eyes_open_no_notch": (9, 9, 1217)}
    cnt_bad = []
    for st, (nr, npart, nw) in exp.items():
        t = comp[comp.analysis_set == st]
        got = (t.n_recordings.max(), t.n_participants.max(), t.n_windows.max())
        if (t.n_recordings.nunique() != 1 or got[0] != nr or got[1] != npart or (nw is not None and got[2] != nw)):
            cnt_bad.append((st, got))
    _check(rows, "V11", "counts", not cnt_bad,
           "recordings / participants / windows per set: primary 40/10/5699, eyes open 9/9/1217, "
           f"eyes open + sub-04 10/10/1284, all windows 40/10/5760, without sub-10 36/9; problems: {cnt_bad}")
    rq = d["retest_qc"]
    _check(rows, "V12", "counts", len(rq) == 100 and rq.recording.nunique() == 100 and (rq.decision != "exclude").all(),
           f"retest recordings: {len(rq)}, excluded {int((rq.decision == 'exclude').sum())}")
    rv = d["retest_verify"]
    _check(rows, "V12b", "counts", len(rv) == 300 and bool(rv.verified.all()),
           f"retest files MD5-verified: {int(rv.verified.sum())} of {len(rv)}")
    rc = d["retest_cmp"]
    pairs = rc.groupby("group").retest_pairs.max().to_dict()
    _check(rows, "V13", "counts", pairs == {"eyes_closed_and_tasks": 80, "eyes_open_possible_ica": 18},
           f"retest pairs (participant x condition x session): {pairs}")

    # 6. Sensitivity analyses re-derived
    pairs_s = [("all_windows", "primary"), ("no_notch", "primary"), ("without_sub10", "primary"),
               ("eyes_open_incl_sub04", "eyes_open"), ("eyes_open_no_notch", "eyes_open")]
    k = ["track", "fs", "feature"]
    found = []
    for sens, ref in pairs_s:
        j = s[s.analysis_set == ref].set_index(k)[["class"]].join(
            s[s.analysis_set == sens].set_index(k)[["class"]], rsuffix="_s")
        for idx, r in j[j["class"] != j["class_s"]].iterrows():
            found.append((sens, *idx, r["class"], r["class_s"]))
    sv = d["sensitivity"]
    listed = [(r.sensitivity, r.track, int(r.fs), r.feature, r.class_reference, r.class_sensitivity)
              for r in sv[sv.feature != "(summary)"].itertuples()]
    _check(rows, "V14", "sensitivity", sorted(map(str, found)) == sorted(map(str, listed)),
           f"class changes re-derived: {found}")

    # 7. Test-retest ratios
    rt = d["retest"]
    worst_r = 0.0
    for (tr, f, grp), g in rt.groupby(["track", "feature", "group"]):
        m = g.rec_diff.abs().mean()
        c = rc[(rc.track == tr) & (rc.feature == f) & (rc.group == grp)]
        worst_r = max(worst_r, float((c.retest_rec_mae - m).abs().max()))
        cc = c[c.ratio_rec.notna()]
        set_name = "primary" if grp == "eyes_closed_and_tasks" else "eyes_open"
        for r in cc.itertuples():
            mae = s[(s.analysis_set == set_name) & (s.track == tr) & (s.fs == r.fs) & (s.feature == f)]["mae"].iloc[0]
            worst_r = max(worst_r, abs(mae / m - r.ratio_rec))
    _check(rows, "V15", "test-retest", worst_r < 1e-9, f"session-to-session MAE and ratios recomputed; max error {worst_r:.1e}")

    # 8. Notch: classification identical with and without
    nn = [x for x in found if x[0] in ("no_notch", "eyes_open_no_notch")]
    _check(rows, "V16", "sensitivity", not nn, "no class changes without the CalmSync notch")

    # 9. Internal arithmetic consistency of attenuation effects
    g100 = s[(s.analysis_set == "primary") & (s.track == "A") & (s.fs == 100)].set_index("feature")
    pred_bc = -0.713 * g100.loc["gamma", "bias"]  # βc responds to ln γ with slope −0.713
    _check(rows, "V17", "corrected features", abs(pred_bc - g100.loc["beta_c", "bias"]) < 0.002,
           f"βc shift at 100 Hz predicted from γ shift: {pred_bc:+.4f}; observed {g100.loc['beta_c', 'bias']:+.4f}")
    tc = s[(s.analysis_set == "primary") & (s.feature == "theta_c") & (s["class"] != "unavailable")]
    th = s[(s.analysis_set == "primary") & (s.feature.isin(["theta", "delta"]))].pivot_table(
        index=["track", "fs"], columns="feature", values="bias")
    pred_tc = (th["theta"] - 0.595 * th["delta"]).reindex(tc.set_index(["track", "fs"]).index)
    _check(rows, "V18", "corrected features", np.allclose(pred_tc.to_numpy(), tc.bias.to_numpy(), atol=1e-4),
           "θc shift equals ln θ shift − 0.595·ln δ shift at every rate and track")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic mechanism checks
# ---------------------------------------------------------------------------

def mechanism_checks(cfg: dict, seconds: int = 300, seed: int = 4) -> pd.DataFrame:
    """Run the real Phase 2/3 pipeline on synthetic 1/f-like noise (no EEG) and report the mean
    relative change per feature and rate. It tests mechanisms only: the direction and rough size
    expected from the processing chain, without any brain signal."""
    from . import phase2
    rng = np.random.default_rng(seed)
    n = seconds * cfg["source_fs"]
    f = np.fft.rfftfreq(n, 1 / cfg["source_fs"])
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** -0.75          # power ~ 1/f^1.5
    x = np.stack([np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(len(f))), n) for _ in range(2)])
    x = 20 * x / x.std()
    df = phase2.extract_recording(x, cfg)
    rows = []
    for (tr, fs), g in df.groupby(["track", "fs"]):
        ref = df[(df.track == tr) & (df.fs == FS_REF)]
        for feat in ("gamma", "beta_c", "rms_avg", "hjorth_complexity_avg", "wavelet_entropy_avg", "spectral_entropy_avg",
                     "alpha", "beta", "kurtosis_avg"):
            a, b = ref[feat].to_numpy(), g[feat].to_numpy()
            if not np.isfinite(b).any():
                rows.append({"track": tr, "fs": fs, "feature": feat, "change": np.nan, "unit": "unavailable"})
                continue
            if feat in LOG_FEATURES or feat.startswith(("wavelet", "spectral")):
                ch, unit = 100 * (np.exp(np.nanmean(np.log(b / a))) - 1), "%"
            else:
                ch, unit = float(np.nanmean(b - a)), "difference"
            rows.append({"track": tr, "fs": fs, "feature": feat, "change": ch, "unit": unit})
    return pd.DataFrame(rows)


def haar_levels() -> pd.DataFrame:
    rows = []
    for fs in [FS_REF] + RATES:
        ny = fs / 2
        r = {"fs": fs}
        for k in range(1, 5):
            r[f"D{k}_hz"] = f"{ny / 2 ** k:.1f}–{ny / 2 ** (k - 1):.1f}"
        r["A4_hz"] = f"0–{ny / 16:.1f}"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Final tables
# ---------------------------------------------------------------------------

EXPLAIN = {
    "band": "All needed frequencies lie below every anti-alias passband edge (≥ 32 Hz); the same 1 Hz Welch bins are "
            "integrated at every rate, so the value is preserved.",
    "ratio30": "Ratio of band powers that all lie at or below 30 Hz; numerator and denominator are both preserved.",
    "gamma": "Needs 30–45 Hz. At 100 Hz the anti-alias filter is flat only to 40 Hz, so 40–45 Hz is attenuated "
             "(about −3 % power); at 80 Hz Nyquist is 40 Hz and the band cannot be computed as defined.",
    "total45": "The definition uses the 0.5–45 Hz total (or bins up to 45 Hz). At 100 Hz the 40–45 Hz part is attenuated "
               "(changes ≤ 0.2 %); at 80 Hz the total cannot be formed as defined. Track B uses a 0.5–30 Hz total instead.",
    "MWI": "rel_θ/rel_α: the shared 0.5–45 Hz total almost cancels, so the value barely moves (≤ 0.03 %), but as defined it "
           "references the 45 Hz total and is not computable at 80 Hz. The Track B substitute (0.5–30 Hz total) is "
           "stable at every rate.",
    "FAA": "Log ratio of alpha power between channels; alpha (8–13 Hz) is far below every Nyquist limit.",
    "spectral_entropy": "Entropy over PSD bins up to 45 Hz: at 100 Hz the top bins are attenuated (−0.2 %); at 80 Hz the "
                        "45 Hz bins do not exist, so the definition (and #bins normaliser) cannot be applied. Track B "
                        "(bins 0.5–30 Hz) is stable at every rate.",
    "wavelet": "A 4-level Haar decomposition splits 0–Nyquist into octaves, so each level covers different frequencies at "
               "each rate (A4 = 0–15.6 Hz at 500 Hz but 0–2.5 Hz at 80 Hz). At 500 Hz nearly all EEG energy sits in one "
               "or two sets, so entropy is low; at lower rates the same EEG spreads over more sets and entropy rises. "
               "The number changes meaning, not just value. Track B replaces it with a fixed-band substitute.",
    "rms": "Time-domain amplitude of the whole signal. The anti-alias filter removes 40–45 Hz (100 Hz) or 32–45 Hz (80 Hz) "
           "content, which carries little power, so RMS falls only slightly (−0.6 % at 80 Hz; −1.7 % eyes open).",
    "kurtosis": "Shape of the amplitude distribution, dominated by slow, large deflections (blinks, movements) that are "
                "kept at every rate; removing low-power high frequencies barely changes it.",
    "hjorth": "Computed from first and second sample differences. The first difference approximates the derivative with "
              "gain 2·sin(πf/fs) instead of 2πf/fs; as fs falls, f/fs grows and higher frequencies are under-weighted, "
              "so the mobility ratio no longer cancels and complexity falls. In Track A the narrower bandwidth at 100 and "
              "80 Hz adds to the decrease. The ranking of recordings is preserved; the level is not.",
    "coh": "Coherence within bands ≤ 30 Hz with 1 Hz Welch segments at every rate; phase and amplitude relations between "
           "Fp1 and Fp2 are preserved by identical filtering of both channels.",
    "theta_c": "Combination of ln θ and ln δ, both preserved, so θc is preserved.",
    "beta_c": "Contains −0.713·ln γ. At 100 Hz the −3 % γ attenuation raises βc by about +0.023 (0.713 × 0.032); at 80 Hz "
              "γ, and therefore βc, cannot be computed as defined.",
    "rest": "Needs rest recorded after the session (and a baseline rest). ds004148 records rest only at the start of each "
            "session, so this feature is unavailable at every rate, including 500 Hz. This is a dataset limitation, not a "
            "sampling-rate effect.",
}
EXPLAIN_KEY = {"delta": "band", "theta": "band", "alpha": "band", "beta": "band", "low_beta": "band", "high_beta": "band",
               "gamma": "gamma", "rel_delta": "total45", "rel_theta": "total45", "rel_alpha_avg": "total45",
               "EI": "ratio30", "TBR": "ratio30", "arousal": "ratio30", "MWI": "MWI", "fatigue": "ratio30",
               "alpha_share": "ratio30", "theta_alpha": "ratio30", "low_high_beta": "ratio30",
               "high_beta_share": "total45", "stress_index": "ratio30", "FAA": "FAA",
               "spectral_entropy_fp1": "spectral_entropy", "spectral_entropy_avg": "spectral_entropy",
               "wavelet_entropy_fp1": "wavelet", "wavelet_entropy_avg": "wavelet", "rms_avg": "rms",
               "kurtosis_avg": "kurtosis", "kurtosis_fp1": "kurtosis", "hjorth_complexity_avg": "hjorth",
               "coh_theta": "coh", "coh_alpha": "coh", "coh_beta": "coh", "theta_c": "theta_c", "beta_c": "beta_c",
               "res_theta": "rest", "rTR_theta": "rest", "rTR_alpha": "rest"}
EXPLAIN_B = {
    "total45": "Track B substitute: total and bins restricted to 0.5–30 Hz, which every rate carries; stable everywhere.",
    "spectral_entropy": "Track B substitute: entropy over 0.5–30 Hz bins; stable at every rate.",
    "wavelet": "Track B substitute (not CalmSync's definition): entropy of PSD energy in fixed bands 0.5–4, 4–8, 8–16, "
               "16–30 Hz; the bands do not move with the rate, so the value is stable.",
    "rms": "Same formula on a 0.5–30 Hz signal, identical at every rate; stable.",
    "kurtosis": "Same formula on a 0.5–30 Hz signal; stable.",
    "hjorth": "Same formula on a 0.5–30 Hz signal. Bandwidth no longer differs, but the first-difference effect remains: "
              "complexity still falls with the rate (−0.9 % at 242 Hz to −9.8 % at 80 Hz).",
}

INFO_LOSS = {
    "band": "None: needed band ≤ 30 Hz is inside the flat passband at every rate.",
    "ratio30": "None: all bands ≤ 30 Hz.",
    "gamma": "100 Hz: 40–45 Hz attenuated (partial loss). 80 Hz: 40–45 Hz absent (cannot be computed).",
    "total45": "100 Hz: top of total (40–45 Hz) attenuated. 80 Hz: 40–45 Hz absent (cannot be computed as defined).",
    "MWI": "100 Hz: 40–45 Hz of the total attenuated. 80 Hz: total cannot be formed as defined.",
    "FAA": "None.",
    "spectral_entropy": "100 Hz: bins 40–45 Hz attenuated. 80 Hz: bins above 40 Hz absent.",
    "wavelet": "No band is lost below 32 Hz, but level-to-frequency mapping changes at every rate.",
    "rms": "Signal bandwidth 45 Hz at 500–128 Hz, reduced to 40 Hz (100 Hz) and 32 Hz (80 Hz).",
    "kurtosis": "Signal bandwidth reduced to 40 Hz (100 Hz) and 32 Hz (80 Hz); little power there.",
    "hjorth": "Signal bandwidth reduced at 100 and 80 Hz; derivative approximation changes at every rate.",
    "coh": "None.",
    "theta_c": "None.",
    "beta_c": "Via γ: 100 Hz attenuated; 80 Hz cannot be computed.",
    "rest": "Not applicable (no post-task rest in the dataset).",
}
INFO_LOSS_B = {k: "None within 0.5–30 Hz." for k in INFO_LOSS}
INFO_LOSS_B.update({"hjorth": "None within 0.5–30 Hz; derivative approximation still changes with the rate.",
                    "rest": INFO_LOSS["rest"], "gamma": "Not defined in Track B.", "beta_c": "Not defined in Track B."})


def _fmt_change(feature: str, row) -> str:
    if row is None or row["class"] == "unavailable":
        return "not computable"
    if pd.notna(row.get("rel_change_pct")) and feature in REL_FEATURES:
        return f"{row['rel_change_pct']:+.2f} %"
    return f"{row['bias']:+.4f}"


def _ref_stats(rec: pd.DataFrame, st: str, tr: str, feat: str) -> tuple[float, float, float] | None:
    g = rec[(rec.analysis_set == st) & (rec.track == tr) & (rec.feature == feat)]
    if g.empty:
        return None
    g = g.drop_duplicates("recording")  # the 500 Hz reference is the same for every target rate
    q = g["ref"].quantile([0.5, 0.25, 0.75]).to_numpy()
    return tuple(q)


def direction(feature: str, cells: list) -> str:
    """'approximately unchanged' when |relative change| < 1 % (relative features) or the shift is
    < 0.05 between-recording SD (other features) at every computable rate; otherwise the sign of the
    larger changes and the rates at which they occur."""
    vals = []
    for fs, r in zip(RATES, cells):
        if r is None or r["class"] == "unavailable":
            continue
        if feature in REL_FEATURES and pd.notna(r.get("rel_change_pct")):
            v, small = r["rel_change_pct"], abs(r["rel_change_pct"]) < 1.0
        else:
            v, small = r["bias"], r["std_bias"] < 0.05
        vals.append((fs, v, small))
    if not vals:
        return "not computable"
    big = [(fs, v) for fs, v, sm in vals if not sm]
    if not big:
        return "approximately unchanged"
    where = "" if len(big) == len(vals) else " at " + ", ".join(str(fs) for fs, _ in big) + " Hz"
    if all(v > 0 for _, v in big):
        return "increased" + where
    if all(v < 0 for _, v in big):
        return "decreased" + where
    return "mixed"


def final_tables(d: dict) -> dict[str, pd.DataFrame]:
    s, rec, rc = d["summary"], d["recordings"], d["retest_cmp"]
    av = d["availability"].set_index(["track", "fs", "feature"])["status"]
    rows = []
    for key, name, formula, maxf, b_note, unit in CATALOGUE:
        for tr in ("A", "B"):
            ek = EXPLAIN_KEY[key]
            r = {"track": tr, "feature_key": key, "calmsync_name": name,
                 "definition": formula if tr == "A" or b_note == "same" else f"{formula} [Track B: {b_note}]",
                 "track_b_definition": ("" if tr == "A" else ("same as CalmSync" if b_note == "same" else b_note)),
                 "uses_substitute_definition": tr == "B" and b_note not in ("same",) and not b_note.startswith("not defined")
                 and not b_note.startswith("same formula"),
                 "max_frequency_needed_hz": (maxf if isinstance(maxf, int) else
                                             {"haar": "level-dependent", "signal": "whole signal", "rest": "n/a"}[maxf]),
                 "unit": unit,
                 "scale_for_agreement": "log" if key in LOG_FEATURES else "raw"}
            if tr == "B" and isinstance(maxf, int):
                r["max_frequency_needed_hz"] = min(maxf, 30) if key not in ("gamma", "beta_c") else "n/a"
            q = _ref_stats(rec, "primary", tr, key)
            r["ref_500hz_median"], r["ref_500hz_q1"], r["ref_500hz_q3"] = q if q else (np.nan,) * 3
            r["ref_500hz"] = (f"median {q[0]:.4g} (IQR {q[1]:.4g}–{q[2]:.4g}) {unit}" if q else "not computable")
            cells = []
            for fs in RATES:
                c = s[(s.analysis_set == "primary") & (s.track == tr) & (s.fs == fs) & (s.feature == key)]
                c = c.iloc[0] if len(c) else None
                cells.append(c)
                status = av.get((tr, fs, key), "unavailable_no_post_task_rest")
                r[f"availability_{fs}"] = status
                r[f"change_{fs}"] = _fmt_change(key, c)
                r[f"status_{fs}"] = c["class"] if c is not None else "unavailable"
                if c is not None and c["class"] != "unavailable":
                    r[f"rel_change_pct_{fs}"] = c["rel_change_pct"] if key in REL_FEATURES else np.nan
                    r[f"bias_{fs}"] = c["bias"]
                    r[f"mae_{fs}"] = c["mae"]
                    r[f"loa_{fs}"] = f"{c['loa_low']:+.4g} to {c['loa_high']:+.4g}"
                    r[f"pearson_{fs}"] = c["pearson"]
                    r[f"spearman_{fs}"] = c["spearman"]
                    r[f"r_win_median_{fs}"] = c["r_win_median"]
                    r[f"std_bias_{fs}"] = c["std_bias"]
                    x = rc[(rc.group == "eyes_closed_and_tasks") & (rc.track == tr) & (rc.fs == fs) & (rc.feature == key)]
                    r[f"ratio_to_retest_{fs}"] = x.ratio_rec.iloc[0] if len(x) else np.nan
                eo = s[(s.analysis_set == "eyes_open") & (s.track == tr) & (s.fs == fs) & (s.feature == key)]
                r[f"status_eyes_open_{fs}"] = eo["class"].iloc[0] if len(eo) else "unavailable"
            r["direction"] = direction(key, cells)
            r["information_loss"] = INFO_LOSS[ek] if tr == "A" else INFO_LOSS_B.get(ek, "None within 0.5–30 Hz.")
            sts = [r[f"status_{fs}"] for fs in RATES]
            r["status_summary"] = _summ(sts)
            r["unavailability_cause"] = _cause(key, tr, [r[f"availability_{fs}"] for fs in RATES])
            r["explanation"] = (EXPLAIN_B.get(ek) if tr == "B" and ek in EXPLAIN_B else EXPLAIN[ek])
            if tr == "B" and key in ("gamma", "beta_c"):
                r["explanation"] = "Not defined in Track B: needs frequencies above 30 Hz."
            rows.append(r)
    full = pd.DataFrame(rows)
    return {"final": full, "A": full[full.track == "A"], "B": full[full.track == "B"],
            "summary": availability_reliability(full)}


def _summ(sts: list[str]) -> str:
    lab = [f"{fs}:{st}" for fs, st in zip(RATES, sts)]
    if len(set(sts)) == 1:
        return f"{sts[0]} at all rates"
    return "; ".join(lab)


def _cause(key: str, tr: str, avs: list[str]) -> str:
    if "unavailable_no_post_task_rest" in avs:
        return "dataset: no post-task rest recorded (independent of sampling rate)"
    if "not_defined_in_track" in avs:
        return "track design: Track B is limited to 0.5–30 Hz"
    bad = [fs for fs, a in zip(RATES, avs) if a == "unavailable_above_nyquist"]
    return f"sampling rate: needed frequency ≥ Nyquist at {', '.join(map(str, bad))} Hz" if bad else ""


def availability_reliability(full: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in full.itertuples():
        d = r._asdict()
        sts = [d[f"status_{fs}"] for fs in RATES]
        eo = [d[f"status_eyes_open_{fs}"] for fs in RATES]
        comp = [fs for fs, st in zip(RATES, sts) if st != "unavailable"]
        stable = [fs for fs, st in zip(RATES, sts) if st == "stable"]
        rows.append({"track": r.track, "feature_key": r.feature_key, "calmsync_name": r.calmsync_name,
                     "computable_at_hz": ", ".join(map(str, comp)) or "none",
                     "stable_at_hz": ", ".join(map(str, stable)) or "none",
                     "lowest_rate_stable_hz": min(stable) if stable else np.nan,
                     "status_eyes_closed_tasks": "; ".join(f"{fs}:{st}" for fs, st in zip(RATES, sts)),
                     "status_eyes_open": "; ".join(f"{fs}:{st}" for fs, st in zip(RATES, eo)),
                     "direction": r.direction, "unavailability_cause": r.unavailability_cause,
                     "category": _category(r.feature_key, r.track, sts)})
    return pd.DataFrame(rows)


def _category(key: str, tr: str, sts: list[str]) -> str:
    if all(st == "unavailable" for st in sts):
        return "not computable in this dataset/track"
    if all(st == "stable" for st in sts):
        return "reliable at all tested rates"
    if all(st in ("stable", "unavailable") for st in sts):
        return "reliable where computable; not computable at the lowest rate(s)"
    return "distorted (changed or degraded) at one or more rates"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def change_figure(full: pd.DataFrame, out: Path) -> None:
    """Final comparison: status colour and change relative to 500 Hz, per feature and rate."""
    from matplotlib.patches import Rectangle
    from .phase3_figures import CLASS_COLORS, _plt
    plt = _plt()
    feats = [c[0] for c in CATALOGUE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 12.5), sharey=True)
    for ax, tr in zip(axes, ("A", "B")):
        t = full[full.track == tr].set_index("feature_key").reindex(feats)
        for i, f in enumerate(feats):
            for j, fs in enumerate(RATES):
                st = t.loc[f, f"status_{fs}"]
                txt = t.loc[f, f"change_{fs}"]
                if st == "unavailable":
                    txt = {"unavailable_no_post_task_rest": "no rest data", "not_defined_in_track": "not in track"}.get(
                        t.loc[f, f"availability_{fs}"], "> Nyquist")
                ax.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, color=CLASS_COLORS[st], lw=0))
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=6.8, color="#0b0b0b")
        ax.set_xlim(0, len(RATES))
        ax.set_ylim(len(feats), 0)
        ax.set_xticks(np.arange(len(RATES)) + 0.5, [f"{fs} Hz" for fs in RATES])
        ax.set_yticks(np.arange(len(feats)) + 0.5, feats)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Track A: CalmSync definitions" if tr == "A" else "Track B: 0.5–30 Hz common support",
                     loc="left", fontsize=10)
    fig.text(0.01, -0.025, "Cell text: change of recording means vs 500 Hz (% for ratio-scale and bounded features; "
             "difference in feature units for FAA, kurtosis, θc, βc). Colour: green stable · amber changed · red degraded · "
             "grey not computable.\nEyes closed + tasks, 40 recordings, 10 participants. Track B wavelet entropy is a "
             "fixed-band substitute, not CalmSync's definition.", fontsize=7.5, color="#666666")
    fig.suptitle("How each CalmSync feature changes when 500 Hz EEG is resampled", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "fig14_final_feature_changes.png")
    plt.close(fig)


def figures(d: dict, full: pd.DataFrame, out: Path) -> list[str]:
    from .phase3_figures import mae_figure
    out.mkdir(parents=True, exist_ok=True)
    mae_figure(d["summary"], out)          # fig06 with the corrected axis label
    change_figure(full, out)
    return sorted(p.name for p in out.glob("*.png"))


# ---------------------------------------------------------------------------
# Document checks
# ---------------------------------------------------------------------------

def number_claims(text: str, claims: list[tuple]) -> pd.DataFrame:
    """Each claim: (label, value from the CSVs, number as written, tolerance, text snippet).
    PASS when the snippet occurs in the document and the CSV value matches the written number."""
    rows = []
    for label, value, written, tol, snippet in claims:
        num = float(written.replace("−", "-"))
        ok_text = snippet in text
        ok_val = abs(value - num) <= tol
        rows.append({"claim": label, "csv_value": round(float(value), 6), "written": written, "snippet": snippet,
                     "result": "PASS" if ok_text and ok_val else "FAIL",
                     "detail": ("" if ok_text else "snippet not found; ") + ("" if ok_val else "value differs")})
    return pd.DataFrame(rows)


STABLE_EVERYWHERE = ["delta", "theta", "alpha", "beta", "low_beta", "high_beta", "EI", "TBR", "arousal", "fatigue",
                     "alpha_share", "theta_alpha", "low_high_beta", "stress_index", "FAA", "kurtosis_avg", "kurtosis_fp1",
                     "coh_theta", "coh_alpha", "coh_beta", "theta_c"]


def key_numbers(d: dict) -> dict:
    """Numbers quoted in the Phase 3 and final reports, computed from the CSVs."""
    s, rc, rt, ne, pk = d["summary"], d["retest_cmp"], d["retest"], d["notch"], d["peak"]
    cell = lambda st, tr, fs, f, k: s[(s.analysis_set == st) & (s.track == tr) & (s.fs == fs)  # noqa: E731
                                      & (s.feature == f)][k].iloc[0]
    k = {}
    se = s[s.analysis_set.isin(SETS_MAIN) & s.feature.isin(STABLE_EVERYWHERE)]
    k["max_abs_rel_stable_everywhere"] = se.rel_change_pct.abs().max()
    p = se[se.analysis_set == "primary"]
    k["min_pearson_primary"] = p.pearson.min()
    k["min_spearman_primary"] = p.spearman.min()
    k["min_rwin_primary"] = p.r_win_median.min()
    k["min_spearman_eo"] = se[se.analysis_set == "eyes_open"].spearman.min()
    k["rms_A80"] = cell("primary", "A", 80, "rms_avg", "rel_change_pct")
    k["rms_A80_eo"] = cell("eyes_open", "A", 80, "rms_avg", "rel_change_pct")
    k["gamma_A100"] = cell("primary", "A", 100, "gamma", "rel_change_pct")
    k["gamma_A100_eo"] = cell("eyes_open", "A", 100, "gamma", "rel_change_pct")
    k["betac_A100"] = cell("primary", "A", 100, "beta_c", "bias")
    k["se_A100"] = cell("primary", "A", 100, "spectral_entropy_avg", "rel_change_pct")
    for tr in "AB":
        for fs in RATES:
            k[f"hjorth_{tr}{fs}"] = cell("primary", tr, fs, "hjorth_complexity_avg", "rel_change_pct")
            k[f"we_{tr}{fs}"] = cell("primary", tr, fs, "wavelet_entropy_avg", "rel_change_pct")
    k["hjorth_min_r"] = s[(s.analysis_set == "primary") & (s.feature == "hjorth_complexity_avg")].pearson.min()
    k["we_eo_A242_rho"] = cell("eyes_open", "A", 242, "wavelet_entropy_avg", "spearman")
    c = d["by_condition"].merge(s[["analysis_set", "track", "fs", "feature", "class"]])
    k["min_cond_r_stable"] = c[c["class"] == "stable"].pearson.min()
    pp = d["participants"].merge(s[["analysis_set", "track", "fs", "feature", "class"]])
    k["min_part_rwin_stable"] = pp[pp["class"] == "stable"].r_win_median.min()
    n5 = ne[(ne.group == "eyes_closed_and_tasks") & (ne.fs == FS_REF)]
    k["notch_max"] = n5.rel_change_pct.abs().max()
    k["notch_max_non_gamma"] = n5[n5.feature != "gamma"].rel_change_pct.abs().max()
    s10 = pk[(pk.subject == "sub-10") & pk.prominent]
    k["s10_db_min"], k["s10_db_max"] = s10.prominence_db.min(), s10.prominence_db.max()
    for b in ("beta", "high_beta", "gamma"):
        k[f"s10_{b}_min"], k[f"s10_{b}_max"] = s10[f"excess_share_{b}_pct"].min(), s10[f"excess_share_{b}_pct"].max()
    x = rc[~rc.feature.str.contains("wavelet_entropy|hjorth") & rc.ratio_rec.notna()]
    k["retest_max_other"] = x.ratio_rec.max()
    for fs in RATES:
        k[f"retest_hjorth_A{fs}"] = rc[(rc.group == "eyes_closed_and_tasks") & (rc.track == "A") & (rc.fs == fs)
                                       & (rc.feature == "hjorth_complexity_avg")].ratio_rec.iloc[0]
    hb = rc[(rc.group == "eyes_closed_and_tasks") & (rc.track == "B") & (rc.feature == "hjorth_complexity_avg")]
    k["retest_hjorth_B_min"], k["retest_hjorth_B_max"] = hb.ratio_rec.min(), hb.ratio_rec.max()
    we = rc[(rc.track == "A") & rc.feature.str.startswith("wavelet") & rc.ratio_rec.notna()]
    for grp, lab in (("eyes_closed_and_tasks", "ec"), ("eyes_open_possible_ica", "eo")):
        g = we[we.group == grp]
        k[f"retest_we_{lab}_min"], k[f"retest_we_{lab}_max"] = g.ratio_rec.min(), g.ratio_rec.max()
    r4 = rt[(rt.track == "A") & (rt.group == "eyes_closed_and_tasks") & rt.feature.isin(["alpha", "theta", "beta", "TBR"])]
    pct = r4.groupby("feature").rec_diff.apply(lambda v: 100 * np.expm1(v.abs().mean()))
    k["retest_pct_min"], k["retest_pct_max"] = pct.min(), pct.max()
    return k


def phase3_report_claims(d: dict, text: str) -> pd.DataFrame:
    k = key_numbers(d)
    C = [("max |change| stable-everywhere features", k["max_abs_rel_stable_everywhere"], "0.07", 0.005, "at most 0.07 %"),
         ("min Pearson, eyes closed + tasks", k["min_pearson_primary"], "0.9998", 0.00005, "lowest Pearson r was\n0.9998"),
         ("min Spearman, eyes closed + tasks", k["min_spearman_primary"], "0.995", 0.0005, "lowest Spearman ρ 0.995"),
         ("min within-recording r", k["min_rwin_primary"], "0.998", 0.0005, "median within-recording r 0.998"),
         ("min Spearman eyes open", k["min_spearman_eo"], "0.967", 0.0005, "lowest Spearman ρ was 0.967"),
         ("RMS Track A 80 Hz", k["rms_A80"], "−0.56", 0.005, "RMS fell by 0.56 %"),
         ("RMS Track A 80 Hz eyes open", k["rms_A80_eo"], "−1.7", 0.05, "(1.7 % eyes open)"),
         ("gamma 100 Hz", k["gamma_A100"], "−3.1", 0.05, "gamma power is 3.1 % lower"),
         ("gamma 100 Hz eyes open", k["gamma_A100_eo"], "−3.9", 0.05, "(3.9 % eyes open)"),
         ("βc 100 Hz", k["betac_A100"], "0.023", 0.0005, "βc shifts by +0.023"),
         ("spectral entropy 100 Hz", k["se_A100"], "−0.2", 0.05, "spectral entropy by −0.2 %"),
         ("Hjorth A 242", k["hjorth_A242"], "−1.9", 0.05, "Track A −1.9 %"),
         ("Hjorth A 128", k["hjorth_A128"], "−7.8", 0.05, "−7.8 % (128)"),
         ("Hjorth A 100", k["hjorth_A100"], "−12.4", 0.05, "−12.4 % (100)"),
         ("Hjorth A 80", k["hjorth_A80"], "−17.8", 0.05, "−17.8 % (80)"),
         ("Hjorth B 242", k["hjorth_B242"], "−0.9", 0.05, "Track B −0.9 %"),
         ("Hjorth B 80", k["hjorth_B80"], "−9.8", 0.05, "−9.8 %"),
         ("Hjorth min r", k["hjorth_min_r"], "0.969", 0.001, "r ≥ 0.969"),
         ("wavelet A 242", k["we_A242"], "61", 0.5, "rise by 61 %"),
         ("wavelet A 80", k["we_A80"], "147", 0.5, "147 % (80 Hz)"),
         ("wavelet EO 242 Spearman", k["we_eo_A242_rho"], "0.87", 0.005, "Spearman 0.87"),
         ("min per-condition r", k["min_cond_r_stable"], "0.997", 0.0005, "per-condition Pearson r was\n0.997"),
         ("min per-participant r_win", k["min_part_rwin_stable"], "0.980", 0.0005, "0.980 (sub-05, kurtosis Fp1, 80 Hz)"),
         ("notch max", k["notch_max"], "0.7", 0.05, "at most 0.7 % (gamma, Track A)"),
         ("notch max other", k["notch_max_non_gamma"], "0.16", 0.005, "≤ 0.16 %"),
         ("sub-10 prominence max", k["s10_db_max"], "13", 0.5, "9–13 dB"),
         ("sub-10 high-beta share max", k["s10_high_beta_max"], "43", 0.5, "23–43 %"),
         ("retest max ratio other features", k["retest_max_other"], "0.18", 0.01, "below 0.18 ×"),
         ("retest Hjorth A 80", k["retest_hjorth_A80"], "1.44", 0.005, "1.44 × (80)"),
         ("retest wavelet EC max", k["retest_we_ec_max"], "9.9", 0.05, "4.0–9.9 ×"),
         ("retest wavelet EO max", k["retest_we_eo_max"], "4.1", 0.05, "1.9–4.1 ×"),
         ("retest band-power day-to-day change max", k["retest_pct_max"], "32", 0.5, "28–32 %")]
    return number_claims(text, C)


def final_report_claims(d: dict, text: str) -> pd.DataFrame:
    """Checks the numbers quoted in the prose of the concise final report (tables are generated from the CSV)."""
    k = key_numbers(d)
    text = " ".join(text.split())  # line breaks in the markdown do not matter
    C = [("max |change| ratio-type features", k["max_abs_rel_stable_everywhere"], "0.07", 0.005, "by at most 0.07 %"),
         ("min Pearson, eyes closed + tasks", k["min_pearson_primary"], "0.9998", 0.00005, "at least 0.9998"),
         ("RMS Track A 80 Hz", k["rms_A80"], "−0.56", 0.005, "RMS: at most 0.56 %"),
         ("spectral entropy Track A 100 Hz", k["se_A100"], "−0.21", 0.005, "spectral entropy: −0.21 % at 100 Hz"),
         ("gamma 100 Hz", k["gamma_A100"], "−3.11", 0.005, "Gamma power is 3.11 % lower"),
         ("gamma 100 Hz eyes open", k["gamma_A100_eo"], "−3.9", 0.05, "(gamma −3.9 %)"),
         ("βc 100 Hz", k["betac_A100"], "0.0226", 0.00005, "Δ +0.0226"),
         ("Hjorth A 242", k["hjorth_A242"], "−1.90", 0.005, "falls by 1.90 % at 242 Hz"),
         ("Hjorth A 128", k["hjorth_A128"], "−7.78", 0.005, "7.78 % at 128 Hz"),
         ("Hjorth A 100", k["hjorth_A100"], "−12.42", 0.005, "12.42 % at 100 Hz"),
         ("Hjorth A 80", k["hjorth_A80"], "−17.79", 0.005, "17.79 % at 80 Hz"),
         ("Hjorth B 242", k["hjorth_B242"], "−0.89", 0.005, "falls of 0.89 %"),
         ("Hjorth B 128", k["hjorth_B128"], "−3.78", 0.005, "3.78 %,"),
         ("Hjorth B 100", k["hjorth_B100"], "−6.29", 0.005, "6.29 % and"),
         ("Hjorth B 80", k["hjorth_B80"], "−9.78", 0.005, "9.78 % at the four rates"),
         ("Hjorth min r", k["hjorth_min_r"], "0.969", 0.001, "(r ≥ 0.969)"),
         ("wavelet A 242", k["we_A242"], "61", 0.5, "rises by 61 %, 116 %, 134 % and 147 %"),
         ("wavelet A 128", k["we_A128"], "116", 0.5, "61 %, 116 %"),
         ("wavelet A 100", k["we_A100"], "134", 0.5, "116 %, 134 %"),
         ("wavelet A 80", k["we_A80"], "147", 0.5, "134 % and 147 %"),
         ("retest max ratio other features", k["retest_max_other"], "0.18", 0.01, "below 0.18 times"),
         ("retest Hjorth A 242", k["retest_hjorth_A242"], "0.14", 0.005, "(0.14, 0.59, 0.97 and 1.44 times"),
         ("retest Hjorth A 128", k["retest_hjorth_A128"], "0.59", 0.005, "0.14, 0.59, 0.97"),
         ("retest Hjorth A 100", k["retest_hjorth_A100"], "0.97", 0.005, "0.59, 0.97 and"),
         ("retest Hjorth A 80", k["retest_hjorth_A80"], "1.44", 0.005, "0.97 and 1.44 times"),
         ("retest wavelet EC min", k["retest_we_ec_min"], "4.0", 0.05, "4.0–9.9 times"),
         ("retest wavelet EC max", k["retest_we_ec_max"], "9.9", 0.05, "4.0–9.9 times"),
         ("retest day-to-day % min", k["retest_pct_min"], "28", 0.5, "by 28–32 % on average"),
         ("retest day-to-day % max", k["retest_pct_max"], "32", 0.5, "by 28–32 % on average")]
    return number_claims(text, C)


EXPERIMENT = Path("experiments") / "experiment-01-openeuro-ds004148-feature-analysis"


def main(root: str, run_id: str = "20261209T064627Z") -> None:
    root_p = Path(root)
    exp = root_p / EXPERIMENT
    run_dir = exp / "results" / "runs" / run_id
    out = exp / "results"
    for sub in ("", "track_a", "track_b", "validation"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    d = load_run(run_dir)
    v = validate(d)
    v.to_csv(out / "validation" / "validation_checks.csv", index=False)
    t = final_tables(d)
    t["final"].to_csv(out / "feature_comparison.csv", index=False)
    t["A"].to_csv(out / "track_a" / "feature_comparison_track_a.csv", index=False)
    t["B"].to_csv(out / "track_b" / "feature_comparison_track_b.csv", index=False)
    t["summary"].to_csv(out / "availability_reliability_summary.csv", index=False)
    cfg = yaml.safe_load((root_p / "configs" / "preprocessing.yaml").read_text(encoding="utf-8"))
    mechanism_checks(cfg).to_csv(out / "validation" / "mechanism_checks_synthetic.csv", index=False)
    haar_levels().to_csv(out / "validation" / "haar_level_frequencies.csv", index=False)
    figures(d, t["final"], exp / "figures")
    p3 = (exp / "results" / "runs" / run_id / "analysis_summary.md").read_text(encoding="utf-8")
    phase3_report_claims(d, p3).to_csv(out / "validation" / "validation_phase3_report_claims.csv", index=False)
    rep = exp / "report.md"
    if rep.exists():
        final_report_claims(d, rep.read_text(encoding="utf-8")).to_csv(out / "validation" / "validation_final_report_claims.csv",
                                                                       index=False)
    print(v.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
