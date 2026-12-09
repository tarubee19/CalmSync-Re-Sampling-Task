"""Phase 3: multi-sampling-rate feature comparison.

Run from the Colab notebook (experiments/…/notebooks). Outputs go to
results/phase3/runs/<run_id>/; results/phase3/phase3_report.md shows the latest run.
Plan and pre-registered criteria: docs/phase3_analysis_plan.md, configs/phase3.yaml.

Steps
  reverify        re-hash the 315 session-1 pilot files (Phase 2 step, reused)
  qc              re-run Phase 2 QC; must reproduce the frozen Phase 2 decisions exactly
  extract         features for all 50 session-1 recordings: 2 variants x 2 tracks x 5 rates
  peak            ~30 Hz peak quantification in every recording (sub-10 question)
  retest          download + verify sessions 2 and 3, QC, features at 500 Hz
  analysis        agreement tables, classification, sensitivity analyses, test-retest, notch
  figures         report figures
  report          phase3_report.md
"""

from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import signal

from . import agreement, features, openneuro, phase2, preprocessing as pp, qc
from .phase1 import Run, package_version, utc_now

META = ["recording", "subject", "session", "task", "group", "variant", "track", "fs", "window",
        "t_start_s", "flagged"]
COND_ORDER = ["eyesclosed", "mathematic", "memory", "music", "eyesopen"]


def load_p3(paths) -> dict:
    with open(paths.configs / "phase3.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def feature_names() -> list[str]:
    return [f[0] for f in features.FEATURES]


def variant_cfg(cfg: dict, variant: str) -> dict:
    c = copy.deepcopy(cfg)
    if variant == "no_notch":
        c["conditioning"]["notch"]["enabled"] = False
    elif variant != "primary":
        raise ValueError(variant)
    return c


def start_run(paths, cfg_all: dict, origin: str) -> Run:
    base = paths.root / "results" / "phase3"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = base / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    run = Run(paths, cfg_all, run_id, origin, out, base=base)
    (base / "phase3_report.md").write_text(
        f"# Phase 3 report: run {run_id} IN PROGRESS\n\nNot a result. If this notice remains, "
        f"the run stopped early: see `runs/{run_id}/errors.jsonl`.\n", encoding="utf-8")
    for name in ("phase3.yaml", "preprocessing.yaml"):
        shutil.copyfile(paths.configs / name, out / f"config_{name}")
    run.write_status("in_progress")
    run.log("start", origin=origin, package_version=package_version(paths))
    return run


# ---------------------------------------------------------------------------
# QC (re-run and check against the frozen Phase 2 decisions)
# ---------------------------------------------------------------------------

def qc_step(run: Run) -> dict:
    phase2.qc_step(run, make_figures=False)
    frozen = pd.read_csv(run.paths.root / run.cfg["phase3"]["phase2_decisions"])
    now = run.data["decisions"]
    cols = ["recording", "decision", "n_windows", "n_flagged"]
    a = frozen[cols].sort_values("recording").reset_index(drop=True)
    b = now[cols].sort_values("recording").reset_index(drop=True)
    if len(a) != len(b) or not (a.astype(str) == b.astype(str)).all().all():
        raise RuntimeError("QC re-run does not reproduce the frozen Phase 2 decisions")
    return {"recordings": len(now), "excluded": now[now.decision == "exclude"].recording.tolist(),
            "matches_phase2": True}


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _rec_meta(rid: str, subject: str, session: str, task: str) -> dict:
    return {"recording": rid, "subject": subject, "session": session, "task": task,
            "group": phase2.condition_group(task)}


def extract_step(run: Run) -> dict:
    cfg = run.cfg["preprocessing"]
    p3 = run.cfg["phase3"]
    out = run.out / "features"
    out.mkdir(exist_ok=True)
    dec = run.data["decisions"].set_index("recording")
    frames = []
    for rid, (x, _, wf) in run.data["cache"].items():
        sub, task = rid.split("_", 1)
        for variant in p3["variants"]:
            try:
                df = phase2.extract_recording(x, variant_cfg(cfg, variant), wf)
            except Exception as exc:
                run.error("extract", f"{rid}/{variant}", exc)
                continue
            for k, v in reversed(list(_rec_meta(rid, sub, "ses-session1", task).items())):
                df.insert(0, k, v)
            df.insert(5, "variant", variant)
            df["phase2_decision"] = dec.loc[rid, "decision"]
            frames.append(df)
    win = pd.concat(frames, ignore_index=True)
    win.to_csv(out / "window_features_session1.csv.gz", index=False, float_format="%.8g")
    run.data["windows"] = win
    return {"rows": len(win), "recordings": int(win.recording.nunique())}


# ---------------------------------------------------------------------------
# ~30 Hz peak
# ---------------------------------------------------------------------------

def peak_metrics(y: np.ndarray, fs: int, pk: dict, bands: dict) -> list[dict]:
    """Per channel: largest PSD value in the search range, prominence over the flank
    median, and the power above the flank baseline within ±1 Hz of the peak, as a share
    of beta, high-beta and gamma power (Track A conditioned signal at 500 Hz)."""
    nper = int(pk["welch_segment_s"] * fs)
    f, p = signal.welch(y, fs=fs, nperseg=nper, noverlap=nper // 2, axis=-1)
    s = (f >= pk["search_hz"][0]) & (f <= pk["search_hz"][1])
    fl = np.zeros_like(f, bool)
    for lo, hi in pk["flank_hz"]:
        fl |= (f >= lo) & (f <= hi)
    rows = []
    for ch in range(p.shape[0]):
        i = np.flatnonzero(s)[np.argmax(p[ch, s])]
        base = np.median(p[ch, fl])
        prom = 10 * np.log10(p[ch, i] / base)
        win = (f >= f[i] - 1) & (f <= f[i] + 1)
        excess = np.clip(p[ch] - base, 0, None)
        row = {"channel": ch, "peak_hz": float(f[i]), "prominence_db": float(prom)}
        for b in ("beta", "high_beta", "gamma"):
            lo, hi = bands[b]
            m = (f >= lo) & (f <= hi)
            bp = np.trapezoid(p[ch, m], f[m])
            ex = np.trapezoid(excess[m & win], f[m & win]) if (m & win).sum() > 1 else 0.0
            row[f"excess_share_{b}_pct"] = float(100 * ex / bp)
        rows.append(row)
    return rows


def peak_step(run: Run) -> dict:
    cfg = run.cfg["preprocessing"]
    pk = run.cfg["phase3"]["peak"]
    rows = []
    psd = {"sub10": {}, "others": []}
    nper = int(pk["welch_segment_s"] * cfg["source_fs"])
    for rid, (x, y, _) in run.data["cache"].items():
        sub, task = rid.split("_", 1)
        f, p = signal.welch(y, fs=cfg["source_fs"], nperseg=nper, noverlap=nper // 2, axis=-1)
        psd["f"] = f
        (psd["sub10"].__setitem__(task, p.mean(0)) if sub == "sub-10" else psd["others"].append(p.mean(0)))
        for r in peak_metrics(y, cfg["source_fs"], pk, cfg["bands_hz"]):
            r["channel"] = cfg["channels"][r["channel"]]
            rows.append({"recording": rid, "subject": sub, "task": task, **r})
    df = pd.DataFrame(rows)
    df["prominent"] = df.prominence_db >= pk["prominent_db"]
    out = run.out / "sub10_peak"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "peak_by_recording.csv", index=False)
    run.data["peak"] = df
    run.data["peak_psd"] = psd
    s10 = df[df.subject == "sub-10"]
    return {"sub10_prominent": int(s10.prominent.sum()), "sub10_rows": len(s10),
            "others_prominent": int(df[df.subject != "sub-10"].prominent.sum())}


# ---------------------------------------------------------------------------
# Test-retest data (sessions 2 and 3)
# ---------------------------------------------------------------------------

def retest_step(run: Run, fetch=None) -> dict:
    cfg = run.cfg["preprocessing"]
    rt = run.cfg["phase3"]["retest"]
    man = pd.read_csv(run.paths.root / rt["manifest"], dtype=str).fillna("")
    man["size"] = man["size"].astype(int)
    scratch = Path(rt["scratch_dir"])
    scratch.mkdir(parents=True, exist_ok=True)
    base_url = run.cfg["dataset"]["sources"]["file_base_url"]
    log = openneuro.acquire_manifest(man, Path("."), base_url, scratch, fetch=fetch)
    out = run.out / "retest"
    out.mkdir(exist_ok=True)
    log.to_csv(out / "retest_acquisition.csv", index=False)
    ver = openneuro.verify_tree(man, scratch)
    ver.to_csv(out / "retest_verify.csv", index=False)
    recs = openneuro.recording_table(man, ver, "verified")
    w = cfg["windowing"]
    frames, decs = [], []
    for r in recs.itertuples():
        rid = f"{r.subject}_{r.session}_{r.task}"
        meta = _rec_meta(rid, r.subject, r.session, r.task)
        if not r.complete:
            decs.append({**meta, "decision": "exclude", "reason": f"files failed verification: {r.missing_or_invalid}"})
            continue
        try:
            x, fs = pp.load_channels(scratch / r.vhdr, cfg["channels"])
            if fs != cfg["source_fs"]:
                raise ValueError(f"sampling rate {fs}")
            y = pp.condition(x, fs, cfg, "A")
            starts = pp.window_starts_s(x.shape[-1] / fs, w)
            wf = qc.window_flags(pp.cut_windows(y, fs, starts, w["length_s"]), cfg)
            chq = qc.channel_qc(x, y, fs, cfg["channels"], cfg)
            d, reason = qc.recording_decision(chq, wf, cfg)
            decs.append({**meta, "decision": d, "reason": reason, "n_windows": len(wf),
                         "n_flagged": int(wf.flagged.sum())})
            df = phase2.extract_recording(x, cfg, wf, fs_list=[rt["fs"]])
            for k, v in reversed(list(meta.items())):
                df.insert(0, k, v)
            df.insert(5, "variant", "primary")
            df["phase2_decision"] = d
            frames.append(df)
        except Exception as exc:
            decs.append({**meta, "decision": "exclude", "reason": "error: " + run.error("retest", rid, exc)})
    dec = pd.DataFrame(decs)
    dec.to_csv(out / "retest_qc_decisions.csv", index=False)
    win = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    win.to_csv(out / "window_features_retest.csv.gz", index=False, float_format="%.8g")
    run.data.update(retest_windows=win, retest_decisions=dec)
    return {"files_verified": int(ver.verified.sum()), "files": len(ver),
            "recordings": len(dec), "excluded": int((dec.decision == "exclude").sum())}


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _rel_ok(feat: str, p3: dict) -> bool:
    return feat in p3["relative_change_features"]


def _log(feat: str, p3: dict) -> bool:
    return feat in p3["log_scale_features"]


def pair_windows(win: pd.DataFrame, variant: str, track: str, fs: int, ref_fs: int) -> pd.DataFrame:
    """Rows = (recording, window) with reference and target columns for every feature."""
    keys = ["recording", "window"]
    w = win[(win.variant == variant) & (win.track == track)]
    ref = w[w.fs == ref_fs]
    tgt = w[w.fs == fs]
    m = ref.merge(tgt[keys + feature_names()], on=keys, suffixes=("", "__tgt"), validate="one_to_one")
    return m


def recording_table(pw: pd.DataFrame, feat: str, log_scale: bool, windows: str) -> pd.DataFrame:
    """Per recording: means at both rates (raw), within-recording r and window-level
    bias / MAE on the analysis scale and raw scale."""
    d = pw if windows == "all" else pw[~pw.flagged.astype(bool)]
    a = d[feat].to_numpy(float)
    b = d[feat + "__tgt"].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    if log_scale:
        ok &= (a > 0) & (b > 0)
    d = d.loc[ok, ["recording", "subject", "task", "group"]].copy()
    a, b = a[ok], b[ok]
    d["ref"], d["tgt"] = a, b
    la, lb = (np.log(a), np.log(b)) if log_scale else (a, b)
    d["la"], d["lb"] = la, lb
    d["la2"], d["lb2"], d["lab"] = la * la, lb * lb, la * lb
    d["dl"], d["adl"] = lb - la, np.abs(lb - la)
    d["dr"], d["adr"] = b - a, np.abs(b - a)
    g = d.groupby(["recording", "subject", "task", "group"], sort=True)
    s = g.agg(n_windows=("ref", "size"), ref=("ref", "mean"), tgt=("tgt", "mean"),
              la=("la", "mean"), lb=("lb", "mean"), la2=("la2", "mean"), lb2=("lb2", "mean"),
              lab=("lab", "mean"), win_bias=("dl", "mean"), win_mae=("adl", "mean"),
              win_bias_raw=("dr", "mean"), win_mae_raw=("adr", "mean"),
              ref_win_sd=("la", "std")).reset_index()
    va, vb = s.la2 - s.la ** 2, s.lb2 - s.lb ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        s["r_win"] = (s.lab - s.la * s.lb) / np.sqrt(va * vb)
    s.loc[(va <= 1e-15 * (s.la2 + 1e-300)) | (vb <= 1e-15 * (s.lb2 + 1e-300)), "r_win"] = np.nan
    s = s.drop(columns=["la", "lb", "la2", "lb2", "lab"]).rename(columns={"subject": "participant"})
    return s


def availability_lookup(cfg: dict) -> dict:
    av = phase2.availability_table(cfg)
    return {(r.track, r.fs, r.feature): r.status for r in av.itertuples()}


ANALYSIS_SETS = {
    # name: (group, variant, windows, drop_recordings_extra, include_excluded)
    "primary": ("eyes_closed_and_tasks", "primary", "unflagged", (), False),
    "eyes_open": ("eyes_open_possible_ica", "primary", "unflagged", (), False),
    "eyes_open_incl_sub04": ("eyes_open_possible_ica", "primary", "unflagged", (), True),
    "all_windows": ("eyes_closed_and_tasks", "primary", "all", (), False),
    "no_notch": ("eyes_closed_and_tasks", "primary_no_notch", "unflagged", (), False),
    "without_sub10": ("eyes_closed_and_tasks", "primary", "unflagged", ("sub-10",), False),
    "eyes_open_no_notch": ("eyes_open_possible_ica", "primary_no_notch", "unflagged", (), False),
}
BOOTSTRAP_SETS = ("primary", "eyes_open")


def select_windows(win: pd.DataFrame, group: str, include_excluded: bool, drop_subjects) -> pd.DataFrame:
    w = win[win.group == group]
    if not include_excluded:
        w = w[w.phase2_decision != "exclude"]
    if drop_subjects:
        w = w[~w.subject.isin(drop_subjects)]
    return w


def analyse(win: pd.DataFrame, cfg: dict, p3: dict, sets=ANALYSIS_SETS, bootstrap=BOOTSTRAP_SETS,
            n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    """All agreement tables. Returns a dict of data frames (see analysis_step for files)."""
    ref_fs = p3["reference_fs"]
    av = availability_lookup(cfg)
    crit = p3["classification"]
    bs = p3["bootstrap"]
    n_boot = bs["n"] if n_boot is None else n_boot
    summary, rec_rows, cond_rows, part_rows = [], [], [], []
    cache: dict = {}
    for set_name, (group, vkey, windows, drop, incl) in sets.items():
        variant = "no_notch" if vkey == "primary_no_notch" else "primary"
        w = select_windows(win, group, incl, drop)
        if w.empty:
            continue
        for track in ("A", "B"):
            for fs in p3["targets_hz"]:
                key = (group, variant, track, fs, incl, tuple(drop))
                if key not in cache:
                    cache = {key: pair_windows(w, variant, track, fs, ref_fs)}
                pw = cache[key]
                for feat in feature_names():
                    status = av[(track, fs, feat)]
                    base = {"analysis_set": set_name, "group": group, "variant": variant,
                            "windows": windows, "track": track, "fs": fs, "feature": feat,
                            "availability": status}
                    if status not in features.COMPUTED:
                        summary.append({**base, "class": "unavailable", "class_reason": status})
                        continue
                    lg, ro = _log(feat, p3), _rel_ok(feat, p3)
                    rec = recording_table(pw, feat, lg, windows)
                    c = agreement.criteria(rec, lg, ro)
                    cls, why = agreement.classify(c["r_rec"], c["rho_rec"], c["r_win"], c["std_bias"],
                                                  c["rel_bias"], crit)
                    p = c["paired"]
                    raw = agreement.paired(rec.ref.to_numpy(), rec.tgt.to_numpy(), False, ro)
                    row = {**base, "class": cls, "class_reason": why,
                           "n_recordings": len(rec), "n_participants": rec.participant.nunique(),
                           "n_windows": int(rec.n_windows.sum()),
                           "scale": p.get("scale"), "bias": p.get("bias"), "mae": p.get("mae"),
                           "loa_low": p.get("loa_low"), "loa_high": p.get("loa_high"),
                           "sd_diff": p.get("sd_diff"), "pearson": p.get("pearson"),
                           "spearman": p.get("spearman"), "ccc": p.get("ccc"),
                           "ref_sd_between": p.get("ref_sd"), "std_bias": c["std_bias"],
                           "rel_bias_pct": None if c["rel_bias"] is None else 100 * c["rel_bias"],
                           "rel_change_pct": p.get("rel_change_pct"), "rel_mae_pct": p.get("rel_mae_pct"),
                           "bias_raw": raw.get("bias_raw"), "mae_raw": raw.get("mae_raw"),
                           "loa_low_raw": raw.get("loa_low"), "loa_high_raw": raw.get("loa_high"),
                           "pearson_raw": raw.get("pearson_raw"),
                           "r_win_median": c["r_win"],
                           "r_win_p10": float(np.nanquantile(rec.r_win, 0.1)) if rec.r_win.notna().any() else np.nan,
                           "r_win_p90": float(np.nanquantile(rec.r_win, 0.9)) if rec.r_win.notna().any() else np.nan,
                           "win_bias_median": float(rec.win_bias.median()),
                           "win_mae_median": float(rec.win_mae.median()),
                           "win_mae_raw_median": float(rec.win_mae_raw.median())}
                    if set_name in bootstrap and n_boot > 0:
                        ci = agreement.bootstrap_criteria(rec, lg, ro, n_boot, bs["seed"], bs["ci"])
                        for k, (lo, hi) in ci.items():
                            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
                        row["near_threshold"] = agreement.near_threshold(ci, crit)
                    summary.append(row)
                    if set_name in ("primary", "eyes_open", "eyes_open_incl_sub04"):
                        rec_rows.append(rec.assign(analysis_set=set_name, track=track, fs=fs, feature=feat,
                                                   scale=p.get("scale")))
                    if set_name in ("primary", "eyes_open"):
                        for task, g in rec.groupby("task"):
                            q = agreement.paired(g.ref.to_numpy(), g.tgt.to_numpy(), lg, ro)
                            cond_rows.append({**base, "task": task, **{k: v for k, v in q.items() if k != "error"}})
                        for part, g in rec.groupby("participant"):
                            dl = (np.log(g.tgt) - np.log(g.ref)) if lg else (g.tgt - g.ref)
                            part_rows.append({**base, "participant": part, "n_recordings": len(g),
                                              "rec_bias": float(dl.mean()), "rec_mae": float(dl.abs().mean()),
                                              "win_bias_mean": float(g.win_bias.mean()),
                                              "win_mae_mean": float(g.win_mae.mean()),
                                              "win_mae_raw_mean": float(g.win_mae_raw.mean()),
                                              "r_win_median": float(g.r_win.median()),
                                              "scale": p.get("scale")})
    return {"summary": pd.DataFrame(summary), "recordings": pd.concat(rec_rows, ignore_index=True) if rec_rows else pd.DataFrame(),
            "by_condition": pd.DataFrame(cond_rows), "participants": pd.DataFrame(part_rows)}


def class_matrix(summary: pd.DataFrame, analysis_set: str, track: str) -> pd.DataFrame:
    s = summary[(summary.analysis_set == analysis_set) & (summary.track == track)]
    m = s.pivot(index="feature", columns="fs", values="class")
    return m.reindex(feature_names())


def sensitivity_changes(summary: pd.DataFrame) -> pd.DataFrame:
    """Every cell whose class differs between a sensitivity set and its reference set."""
    pairs = [("all_windows", "primary"), ("no_notch", "primary"), ("without_sub10", "primary"),
             ("eyes_open_incl_sub04", "eyes_open"), ("eyes_open_no_notch", "eyes_open")]
    rows = []
    k = ["track", "fs", "feature"]
    for sens, ref in pairs:
        a = summary[summary.analysis_set == ref].set_index(k)
        b = summary[summary.analysis_set == sens].set_index(k)
        if a.empty or b.empty:
            continue
        j = a[["class", "class_reason"]].join(b[["class", "class_reason"]], rsuffix="_sens", how="inner")
        for idx, r in j[j["class"] != j["class_sens"]].iterrows():
            rows.append({"sensitivity": sens, "reference": ref, **dict(zip(k, idx)),
                         "class_reference": r["class"], "class_sensitivity": r["class_sens"],
                         "reason_reference": r["class_reason"], "reason_sensitivity": r["class_reason_sens"]})
        rows.append({"sensitivity": sens, "reference": ref, "track": "all", "fs": "all", "feature": "(summary)",
                     "class_reference": f"{len(j)} cells compared",
                     "class_sensitivity": f"{int((j['class'] != j['class_sens']).sum())} differ"})
    cols = ["sensitivity", "reference", "track", "fs", "feature", "class_reference", "class_sensitivity",
            "reason_reference", "reason_sensitivity"]
    return pd.DataFrame(rows, columns=cols)


def retest_tables(win1: pd.DataFrame, winr: pd.DataFrame, summary: pd.DataFrame, rec_tab: pd.DataFrame,
                  p3: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Session-to-session differences at 500 Hz and their comparison with rate-induced ones."""
    ref_fs = p3["reference_fs"]
    rows, cmp_rows = [], []
    s1 = win1[(win1.variant == "primary") & (win1.fs == ref_fs) & (win1.phase2_decision != "exclude")]
    sr = winr[(winr.fs == ref_fs) & (winr.phase2_decision != "exclude")]
    for track in ("A", "B"):
        a = s1[(s1.track == track) & ~s1.flagged.astype(bool)]
        for ses, b in sr[(sr.track == track) & ~sr.flagged.astype(bool)].groupby("session"):
            for feat in feature_names():
                lg = _log(feat, p3)
                ma = a.groupby(["subject", "task", "group"])[feat].mean()
                mb = b.groupby(["subject", "task", "group"])[feat].mean()
                j = pd.concat([ma.rename("s1"), mb.rename("sk")], axis=1).dropna()
                if j.empty:
                    continue
                if lg:
                    j = j[(j.s1 > 0) & (j.sk > 0)]
                    d = np.log(j.sk) - np.log(j.s1)
                else:
                    d = j.sk - j.s1
                # Window level: window i in session k vs window i in session 1, both unflagged.
                wa = a[["subject", "task", "window", feat]]
                wb = b[["subject", "task", "window", feat]]
                ww = wa.merge(wb, on=["subject", "task", "window"], suffixes=("_1", "_k")).dropna()
                if lg:
                    ww = ww[(ww[f"{feat}_1"] > 0) & (ww[f"{feat}_k"] > 0)]
                    wd = np.log(ww[f"{feat}_k"]) - np.log(ww[f"{feat}_1"])
                else:
                    wd = ww[f"{feat}_k"] - ww[f"{feat}_1"]
                ww = ww.assign(ad=wd.abs())
                wmae = ww.groupby(["subject", "task"]).ad.mean()
                for (sub, task, grp), dv in d.items():
                    rows.append({"track": track, "session": ses, "feature": feat, "participant": sub,
                                 "task": task, "group": grp, "scale": "log" if lg else "raw",
                                 "rec_diff": float(dv),
                                 "win_mae": float(wmae.get((sub, task), np.nan))})
    rt = pd.DataFrame(rows)
    if rt.empty:
        return rt, pd.DataFrame()
    bands = p3["retest"]["ratio_bands"]
    for (track, feat, grp), g in rt.groupby(["track", "feature", "group"]):
        rt_mae = float(g.rec_diff.abs().mean())
        rt_wmae = float(g.win_mae.mean())
        set_name = "primary" if grp == "eyes_closed_and_tasks" else "eyes_open"
        for fs in p3["targets_hz"]:
            s = summary[(summary.analysis_set == set_name) & (summary.track == track)
                        & (summary.fs == fs) & (summary.feature == feat)]
            if s.empty:
                continue
            s = s.iloc[0]
            row = {"group": grp, "track": track, "fs": fs, "feature": feat, "class": s["class"],
                   "scale": g.scale.iloc[0], "retest_pairs": len(g),
                   "retest_participants": g.participant.nunique(),
                   "retest_rec_mae": rt_mae, "retest_win_mae": rt_wmae}
            if s["class"] != "unavailable":
                row["rate_rec_mae"] = s["mae"]
                row["rate_win_mae"] = s["win_mae_median"]
                r = rec_tab[(rec_tab.analysis_set == set_name) & (rec_tab.track == track)
                            & (rec_tab.fs == fs) & (rec_tab.feature == feat)]
                row["rate_win_mae"] = float(r.win_mae.mean()) if len(r) else np.nan
                row["ratio_rec"] = row["rate_rec_mae"] / rt_mae if rt_mae > 0 else np.nan
                row["ratio_win"] = row["rate_win_mae"] / rt_wmae if rt_wmae > 0 else np.nan
                rr = row["ratio_rec"]
                row["vs_retest"] = ("n/a" if not np.isfinite(rr) else "well_below" if rr < bands["well_below"]
                                    else "below" if rr < bands["below"] else "at_or_above")
            cmp_rows.append(row)
    return rt, pd.DataFrame(cmp_rows)


def notch_effect(win: pd.DataFrame, p3: dict) -> pd.DataFrame:
    """Notch vs no notch, same windows, every rate: recording-level agreement."""
    rows = []
    base = win[(win.phase2_decision != "exclude") & ~win.flagged.astype(bool)]
    for (grp, track, fs), g in base.groupby(["group", "track", "fs"]):
        a = g[g.variant == "no_notch"].set_index(["recording", "window"])
        b = g[g.variant == "primary"].set_index(["recording", "window"])
        for feat in feature_names():
            j = pd.concat([a[feat].rename("ref"), b[feat].rename("tgt")], axis=1).dropna()
            if j.empty:
                continue
            m = j.groupby(level=0).mean()
            q = agreement.paired(m.ref.to_numpy(), m.tgt.to_numpy(), _log(feat, p3), _rel_ok(feat, p3))
            rows.append({"group": grp, "track": track, "fs": fs, "feature": feat,
                         **{k: v for k, v in q.items() if k != "error"}})
    return pd.DataFrame(rows)


def analysis_step(run: Run, n_boot: int | None = None) -> dict:
    cfg = run.cfg["preprocessing"]
    p3 = run.cfg["phase3"]
    out = run.out / "analysis"
    out.mkdir(exist_ok=True)
    win = run.data["windows"]
    t = analyse(win, cfg, p3, n_boot=n_boot)
    t["summary"].to_csv(out / "feature_comparison_all_sets.csv", index=False)
    prim = t["summary"][t["summary"].analysis_set.isin(["primary", "eyes_open"])]
    prim.to_csv(out / "feature_comparison_primary.csv", index=False)
    t["recordings"].to_csv(out / "recording_level_values.csv.gz", index=False, float_format="%.8g")
    t["by_condition"].to_csv(out / "feature_comparison_by_condition.csv", index=False)
    t["participants"].to_csv(out / "participant_summary.csv", index=False)
    av = phase2.availability_table(cfg)
    av.to_csv(out / "feature_availability.csv", index=False)
    stab = stability_table(t["summary"])
    stab.to_csv(out / "feature_stability_availability.csv", index=False)
    sens = sensitivity_changes(t["summary"])
    sens.to_csv(out / "sensitivity_class_changes.csv", index=False)
    ne = notch_effect(win, p3)
    ne.to_csv(out / "notch_effect.csv", index=False)
    run.data.update(analysis=t, stability=stab, sensitivity=sens, notch=ne)
    res = {"cells": len(t["summary"]), "sensitivity_changes": int((sens.feature != "(summary)").sum()) if len(sens) else 0}
    if "retest_windows" in run.data and len(run.data["retest_windows"]):
        rt, cmp = retest_tables(win, run.data["retest_windows"], t["summary"], t["recordings"], p3)
        rt.to_csv(out / "retest_differences.csv", index=False)
        cmp.to_csv(out / "retest_comparison.csv", index=False)
        run.data.update(retest=rt, retest_cmp=cmp)
        res["retest_rows"] = len(rt)
    return res


def stability_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Feature x rate class table for the primary and eyes-open sets, both tracks, with
    the Phase 2 availability status and the reason. Includes the session-level features."""
    s = summary[summary.analysis_set.isin(["primary", "eyes_open"])]
    cols = ["analysis_set", "track", "feature", "fs", "class", "class_reason", "availability",
            "near_threshold", "n_recordings", "n_participants", "pearson", "spearman", "r_win_median", "std_bias", "rel_change_pct"]
    s = s[[c for c in cols if c in s]].copy()
    extra = []
    for st in ("primary", "eyes_open"):
        for tr in ("A", "B"):
            for f in features.SESSION_LEVEL_UNAVAILABLE:
                for fs in sorted(s.fs.unique()):
                    extra.append({"analysis_set": st, "track": tr, "feature": f, "fs": fs,
                                  "class": "unavailable", "class_reason": "unavailable_no_post_task_rest",
                                  "availability": "unavailable_no_post_task_rest"})
    return pd.concat([s, pd.DataFrame(extra)], ignore_index=True)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(run: Run, fetch=None, retest: bool = True, n_boot: int | None = None,
                 make_figures: bool = True) -> Path:
    from . import phase3_figures, phase3_report
    run.step("reverify", phase2.reverify_step)
    run.step("qc", qc_step, requires=("reverify",))
    run.step("extract", extract_step, requires=("qc",))
    run.step("peak", peak_step, requires=("qc",))
    run.data.pop("cache", None)
    if retest:
        run.step("retest", retest_step, fetch, requires=("qc",))
    run.step("analysis", analysis_step, n_boot, requires=("extract",))
    if make_figures:
        run.step("figures", phase3_figures.figures_step, requires=("analysis",))
    try:
        return phase3_report.report_step(run)
    except Exception as exc:
        run.error("report", "(report)", exc)
        raise
