"""Phase 2: frontal QC, preprocessing pipeline and feature-extraction framework.

Run from the Colab notebook (experiments/…/notebooks). Outputs go to
results/phase2/runs/<run_id>/; results/phase2/phase2_qc_report.md shows the latest run.

Steps:
  reverify_step    re-hash the 315 pilot files against the frozen v1.0.1 manifest
  qc_step          Fp1/Fp2 QC for all 50 recordings, window flags, recording decisions,
                   review of every channel flagged in Phase 1, figures
  smoke_step       run the full pipeline (both tracks, all rates) on two recordings to
                   prove it runs end to end on real data; values are not analysed here
  report_step      phase2_qc_report.md
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import environment, features, openneuro, preprocessing as pp, qc
from .phase1 import Run, package_version, utc_now

EYES_OPEN = "eyesopen"


def load_cfg(paths) -> dict:
    with open(paths.configs / "preprocessing.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def rates(cfg: dict) -> list[int]:
    return [cfg["source_fs"], *cfg["resampling"]["targets_hz"]]


def condition_group(task: str) -> str:
    return "eyes_open_possible_ica" if task == EYES_OPEN else "eyes_closed_and_tasks"


def start_run(paths, cfg_all: dict, origin: str) -> Run:
    base = paths.root / "results" / "phase2"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = base / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    run = Run(paths, cfg_all, run_id, origin, out, base=base)
    (base / "phase2_qc_report.md").write_text(
        f"# Phase 2 QC report: run {run_id} IN PROGRESS\n\nNot a result. If this notice remains, "
        f"the run stopped early: see `runs/{run_id}/errors.jsonl`.\n", encoding="utf-8")
    run.write_status("in_progress")
    run.log("start", origin=origin, package_version=package_version(paths))
    return run


# ---------------------------------------------------------------------------
# Feature extraction for one recording (used by the smoke test and by Phase 3)
# ---------------------------------------------------------------------------

def availability_table(cfg: dict) -> pd.DataFrame:
    aa = cfg["resampling"]["anti_alias"]
    tabs = []
    for track in ("A", "B"):
        for fs in rates(cfg):
            tabs.append(features.availability(fs, track, cfg, pp.resample_spec(cfg["source_fs"], fs, aa)))
    return pd.concat(tabs, ignore_index=True)


def extract_recording(x500: np.ndarray, cfg: dict, flags: pd.DataFrame | None = None,
                      tracks: tuple[str, ...] = ("A", "B"),
                      fs_list: list[int] | None = None) -> pd.DataFrame:
    """Features for every window, rate and track of one recording (Fp1, Fp2 at 500 Hz, µV).

    Rows: one per (track, fs, window). Window start times are identical at every rate.
    QC flags (from the 500 Hz Track A windows) are joined by window index.
    """
    w = cfg["windowing"]
    duration = x500.shape[-1] / cfg["source_fs"]
    starts = pp.window_starts_s(duration, w)
    avail = availability_table(cfg)
    rows = []
    for track in tracks:
        sigs = pp.prepare(x500, cfg, track, fs_list or rates(cfg))
        for fs, y in sigs.items():
            a = avail[(avail.track == track) & (avail.fs == fs)].set_index("feature")["status"].to_dict()
            wins = pp.detrend_poly(pp.cut_windows(y, fs, starts, w["length_s"]), w["detrend_order"])
            for i, win in enumerate(wins):
                rows.append({"track": track, "fs": fs, "window": i, "t_start_s": float(starts[i]),
                             "n_samples": win.shape[-1],
                             **features.window_features(win, fs, track, cfg, a)})
    df = pd.DataFrame(rows)
    if flags is not None:
        df = df.merge(flags[["window", "flagged"]], on="window", how="left")
    return df


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def reverify_step(run: Run) -> dict:
    man = pd.read_csv(run.paths.configs / "pilot_manifest_v1.0.1.csv", dtype=str).fillna("")
    man["size"] = man["size"].astype(int)
    ver = openneuro.verify_tree(man, run.paths.raw)
    ver.to_csv(run.out / "raw_reverify.csv", index=False)
    recs = openneuro.recording_table(man, ver, "verified")
    recs.to_csv(run.out / "recordings.csv", index=False)
    run.data.update(manifest=man, recordings=recs, reverify=ver)
    for r in ver[~ver.verified].itertuples():
        run._append("errors.jsonl", {"utc": utc_now(), "step": "reverify", "item": r.rel_path, "error": r.reason})
    return {"verified": int(ver.verified.sum()), "files": len(ver), "complete": int(recs.complete.sum())}


def qc_step(run: Run, make_figures: bool = True) -> dict:
    cfg = run.cfg["preprocessing"]
    out = run.out / "qc"
    out.mkdir(exist_ok=True)
    chans = cfg["channels"]
    w = cfg["windowing"]
    ch_rows, win_rows, dec_rows, cache = [], [], [], {}
    for r in run.data["recordings"].itertuples():
        rid = f"{r.subject}_{r.task}"
        if not r.complete:
            dec_rows.append({"recording": rid, "subject": r.subject, "task": r.task,
                             "condition_group": condition_group(r.task), "decision": "exclude",
                             "reason": f"raw files failed re-verification: {r.missing_or_invalid}"})
            continue
        try:
            x, fs = pp.load_channels(run.paths.raw / r.vhdr, chans)
            if fs != cfg["source_fs"]:
                raise ValueError(f"sampling rate {fs} != {cfg['source_fs']}")
            y = pp.condition(x, fs, cfg, "A")
            starts = pp.window_starts_s(x.shape[-1] / fs, w)
            wf = qc.window_flags(pp.cut_windows(y, fs, starts, w["length_s"]), cfg)
            chq = qc.channel_qc(x, y, fs, chans, cfg)
            decision, reason = qc.recording_decision(chq, wf, cfg)
            for c in chq.to_dict("records"):
                ch_rows.append({"recording": rid, "subject": r.subject, "task": r.task, **c})
            wf.insert(0, "recording", rid)
            wf["t_start_s"] = starts
            win_rows.append(wf)
            dec_rows.append({"recording": rid, "subject": r.subject, "task": r.task,
                             "condition_group": condition_group(r.task), "decision": decision,
                             "reason": reason, "n_windows": len(wf),
                             "n_flagged": int(wf.flagged.sum()),
                             "n_high_amplitude": int(wf.flag_high_amplitude.sum()),
                             "n_flat": int(wf.flag_flat.sum()),
                             "n_identical_run": int(wf.flag_identical_run.sum())})
            cache[rid] = (x, y, wf)
        except Exception as exc:
            dec_rows.append({"recording": rid, "subject": r.subject, "task": r.task,
                             "condition_group": condition_group(r.task), "decision": "exclude",
                             "reason": "QC error: " + run.error("qc", rid, exc)})
    chdf, wdf, dec = pd.DataFrame(ch_rows), (pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame()), pd.DataFrame(dec_rows)
    chdf.to_csv(out / "frontal_channel_qc.csv", index=False)
    wdf.to_csv(out / "window_flags.csv", index=False)
    dec.to_csv(out / "recording_decisions.csv", index=False)
    table = qc_table(chdf, dec, run.paths.configs / "phase1_flagged_channels.csv", cfg)
    table.to_csv(out / "qc_table.csv", index=False)
    run.data.update(channel_qc=chdf, window_flags=wdf, decisions=dec, qc_table=table, cache=cache)
    if make_figures and cache:
        try:
            figures(cache, dec, out, cfg)
        except Exception as exc:
            run.error("qc_figures", "(figures)", exc)
    return {"recordings": len(dec), "excluded": int((dec.decision == "exclude").sum())}


def qc_table(chdf: pd.DataFrame, dec: pd.DataFrame, phase1_flags: Path, cfg: dict) -> pd.DataFrame:
    """recording, condition, channel, issue, decision, reason."""
    rows = []
    d = dec.set_index("recording")
    # Phase 1 flags, every one reviewed explicitly.
    p1 = pd.read_csv(phase1_flags) if phase1_flags.exists() else pd.DataFrame()
    for r in p1.itertuples():
        rid = f"{r.subject}_{r.task}"
        frontal = r.channel in cfg["channels"]
        rec_dec = d.loc[rid, "decision"] if rid in d.index else "n/a"
        rows.append({"recording": rid, "condition": r.task, "channel": r.channel,
                     "source": "phase1_flag", "issue": f"{r.issue} (SD {r.sd_uv} µV, longest identical run {r.longest_identical_run} samples)",
                     "decision": rec_dec if frontal else "retain_recording",
                     "reason": ((f"Fp channel: decided by frontal QC ({d.loc[rid, 'reason']})" if rid in d.index
                                 else "Fp channel: recording not processed in this run")
                                if frontal else
                                "channel is not used by CalmSync features (Fp1/Fp2 only); recording kept")})
    # Frontal QC findings in this run.
    q = cfg["window_qc"]
    for r in dec.itertuples():
        if getattr(r, "n_flagged", 0) and r.n_flagged > 0:
            rows.append({"recording": r.recording, "condition": r.task, "channel": "Fp1/Fp2",
                         "source": "phase2_window_qc",
                         "issue": f"{r.n_flagged} of {r.n_windows} windows flagged (high amplitude > {q['ptp_uv']:g} µV p-p: "
                                  f"{r.n_high_amplitude}; flat: {r.n_flat}; identical run: {r.n_identical_run})",
                         "decision": r.decision, "reason": r.reason})
        elif r.decision == "exclude":
            rows.append({"recording": r.recording, "condition": r.task, "channel": "Fp1/Fp2",
                         "source": "phase2", "issue": r.reason, "decision": r.decision, "reason": r.reason})
    for r in chdf.itertuples():
        if r.raw_longest_identical_run >= q["identical_run_samples"] or r.raw_n_nonfinite > 0:
            rows.append({"recording": r.recording, "condition": r.task, "channel": r.channel,
                         "source": "phase2_channel_qc",
                         "issue": f"raw identical run {r.raw_longest_identical_run} samples; non-finite {r.raw_n_nonfinite}",
                         "decision": d.loc[r.recording, "decision"], "reason": d.loc[r.recording, "reason"]})
    return pd.DataFrame(rows, columns=["recording", "condition", "channel", "source", "issue", "decision", "reason"])


def figures(cache: dict, dec: pd.DataFrame, out: Path, cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    fs = cfg["source_fs"]
    tasks = ["eyesopen", "eyesclosed", "mathematic", "memory", "music"]
    subs = sorted({k.split("_")[0] for k in cache})
    fig, axes = plt.subplots(len(subs), len(tasks), figsize=(3.2 * len(tasks), 1.9 * len(subs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(subs):
        for j, t in enumerate(tasks):
            ax = axes[i, j]
            item = cache.get(f"{s}_{t}")
            if item is None:
                ax.set_axis_off()
                continue
            x = item[0]
            for k, (ch, col) in enumerate(zip(cfg["channels"], ("#1f77b4", "#d62728"))):
                f, p = signal.welch(x[k], fs=fs, nperseg=fs * 4)
                m = f <= 60
                ax.semilogy(f[m], p[m], lw=0.7, color=col, label=ch)
            ax.axvline(50, color="0.6", lw=0.5, ls=":")
            if i == 0:
                ax.set_title(t, fontsize=9)
            if j == 0:
                ax.set_ylabel(s, fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.supxlabel("Hz (raw, unfiltered; dotted line = 50 Hz)")
    fig.supylabel("PSD (µV²/Hz)")
    fig.tight_layout()
    fig.savefig(out / "psd_fp1_fp2_all_recordings.png", dpi=110)
    plt.close(fig)

    flagged = dec[dec.get("n_flagged", pd.Series(0, index=dec.index)).fillna(0) > 0].recording.tolist()
    for rid in flagged[:12]:
        x, y, wf = cache[rid]
        t = np.arange(y.shape[-1]) / fs
        fig, ax = plt.subplots(2, 1, figsize=(14, 4.5), sharex=True)
        for k, ch in enumerate(cfg["channels"]):
            ax[k].plot(t, y[k], lw=0.4, color="k")
            ax[k].set_ylabel(f"{ch} (µV)")
            for r in wf[wf.flagged].itertuples():
                ax[k].axvspan(r.t_start_s, r.t_start_s + cfg["windowing"]["length_s"], color="tab:red", alpha=0.15, lw=0)
        ax[0].set_title(f"{rid}: Track A conditioned 500 Hz; red = flagged windows")
        ax[1].set_xlabel("s")
        fig.tight_layout()
        fig.savefig(out / f"trace_{rid}.png", dpi=90)
        plt.close(fig)


def smoke_step(run: Run, recordings: tuple[str, ...] = ("sub-01_eyesclosed", "sub-01_eyesopen")) -> dict:
    """Run the full pipeline on real data for two recordings. Checks structure only."""
    cfg = run.cfg["preprocessing"]
    out = run.out / "smoke_test"
    out.mkdir(exist_ok=True)
    avail = availability_table(cfg)
    avail.to_csv(out / "feature_availability.csv", index=False)
    checks, frames = [], []
    for rid in recordings:
        x, _, wf = run.data["cache"][rid]
        df = extract_recording(x, cfg, wf)
        df.insert(0, "recording", rid)
        frames.append(df)
        w = cfg["windowing"]
        for (track, fs), g in df.groupby(["track", "fs"]):
            a = avail[(avail.track == track) & (avail.fs == fs)].set_index("feature")["status"]
            computed = [f for f, s in a.items() if s in features.COMPUTED]
            not_computed = [f for f, s in a.items() if s not in features.COMPUTED]
            checks.append({
                "recording": rid, "track": track, "fs": fs, "windows": len(g),
                "samples_per_window": sorted(g.n_samples.unique().tolist()),
                "samples_ok": bool((g.n_samples == int(w["length_s"] * fs)).all()),
                "starts_match_500": bool(np.allclose(g.t_start_s.values, df[(df.track == track) & (df.fs == cfg["source_fs"])].t_start_s.values)),
                "computed_all_finite": bool(np.isfinite(g[computed].to_numpy(float)).all()),
                "unavailable_all_nan": bool(np.isnan(g[not_computed].to_numpy(float)).all()),
            })
    pd.concat(frames, ignore_index=True).to_csv(out / "smoke_features.csv", index=False)
    ch = pd.DataFrame(checks)
    ch.to_csv(out / "smoke_checks.csv", index=False)
    run.data.update(smoke=ch, availability=avail)
    ok = bool(ch[["samples_ok", "starts_match_500", "computed_all_finite", "unavailable_all_nan"]].all().all())
    if not ok:
        raise RuntimeError("Smoke test structural checks failed; see smoke_test/smoke_checks.csv")
    return {"rows": int(sum(len(f) for f in frames)), "checks_ok": ok}


def _md(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df is None or not len(df):
        return "_none_"
    if max_rows and len(df) > max_rows:
        return df.head(max_rows).to_markdown(index=False) + f"\n\n_{len(df) - max_rows} more rows in the CSV._"
    return df.to_markdown(index=False)


def report_step(run: Run) -> Path:
    d, L = run.data, []
    steps_ok = all(v == "ok" for v in run.steps.values())
    status = "complete" if steps_ok else "incomplete"
    L += [f"# Phase 2 frontal QC and pipeline report — run {run.run_id}", "",
          f"- **Run status: {status.upper()}**",
          f"- Origin: {run.origin}; generated {utc_now()}; package {package_version(run.paths)}",
          f"- Run folder: `results/phase2/runs/{run.run_id}/`", "",
          "> Sections 2–4 describe real ds004148 pilot data. Section 5 is a structural smoke test of the "
          "pipeline on two real recordings; its feature values are not analysed in Phase 2. Code tests "
          "(section 6) use synthetic data only.", "",
          "## 1. Steps", "", _md(pd.DataFrame([{"step": k, "status": v} for k, v in run.steps.items()])), ""]
    ver = d.get("reverify")
    if ver is not None:
        L += ["## 2. Raw data re-verification", "",
              f"- {int(ver.verified.sum())} of {len(ver)} pilot files match the frozen v1.0.1 manifest.",
              f"- Recordings complete: {int(d['recordings'].complete.sum())} of {len(d['recordings'])}.", ""]
    dec = d.get("decisions")
    if dec is not None and len(dec):
        L += ["## 3. Recording decisions (Fp1/Fp2)", "",
              f"- Decisions: {dec.decision.value_counts().to_dict()}",
              "- Rules: exclude only if Fp1 or Fp2 is flat, or if more than 50% of analysis windows are "
              "flagged. Flags: peak-to-peak > 200 µV, SD < 0.5 µV, or ≥ 0.1 s of identical values, on the "
              "Track A conditioned 500 Hz signal. Flagged windows are kept and marked at every rate.", ""]
        cols = [c for c in ["recording", "condition_group", "decision", "n_windows", "n_flagged",
                            "n_high_amplitude", "reason"] if c in dec]
        L += ["### By condition group", ""]
        for grp, g in dec.groupby("condition_group"):
            L += [f"**{grp}** ({len(g)} recordings; windows flagged: "
                  f"{int(g.get('n_flagged', pd.Series(dtype=float)).sum())} of {int(g.get('n_windows', pd.Series(dtype=float)).sum())})", "",
                  _md(g[cols][g.decision != "retain"]) if (g.decision != "retain").any() else "_all retained with no flags_", ""]
    chq = d.get("channel_qc")
    if chq is not None and len(chq):
        chq = chq.assign(group=chq.task.map(condition_group))
        summ = chq.groupby(["group", "channel"]).agg(
            raw_sd_uv=("raw_sd_uv", "median"), cond_robust_sd_uv=("cond_robust_sd_uv", "median"),
            cond_max_abs_uv=("cond_max_abs_uv", "median"), line_noise_db=("line_noise_ratio_db", "median"),
            share_delta=("share_delta", "median"), share_alpha=("share_alpha", "median"),
            share_gamma=("share_gamma", "median")).round(3).reset_index()
        L += ["## 4. Frontal signal summary (medians)", "",
              "Line noise = power density in 49–51 Hz relative to 40–49 and 51–60 Hz, raw signal (dB). "
              "Shares are fractions of 0.5–45 Hz power after Track A conditioning.", "", _md(summ), "",
              "### QC table (every Phase 1 flag reviewed, plus new frontal findings)", "",
              _md(d.get("qc_table")), ""]
    sm = d.get("smoke")
    if sm is not None:
        L += ["## 5. Pipeline smoke test (structure only)", "", _md(sm), "",
              "Feature availability by rate and track: `smoke_test/feature_availability.csv`.", ""]
    ct = d.get("code_tests")
    if ct:
        L += ["## 6. Code tests (synthetic)", "",
              f"- pytest: {ct['tests']} tests, {ct['failures']} failures, {ct['errors']} errors.", ""]
    path = run.out / "phase2_qc_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    shutil.copyfile(path, run.base / "phase2_qc_report.md")
    run.write_status(status)
    return path


def run_pipeline(run: Run, make_figures: bool = True) -> Path:
    run.step("reverify", reverify_step)
    run.step("qc", qc_step, make_figures, requires=("reverify",))
    run.step("smoke", smoke_step, requires=("qc",))
    try:
        return report_step(run)
    except Exception as exc:
        run.error("report", "(report)", exc)
        raise
