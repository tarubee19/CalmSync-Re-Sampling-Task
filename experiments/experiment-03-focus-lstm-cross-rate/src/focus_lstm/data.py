"""Download, filter, window, label and resample. Labels come from the 160 Hz windows only."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[1]
# Reused, unchanged: feature definitions and resampler (Experiment 1), EDF reader and upsampler (Experiment 2).
for p in (REPO / "src", REPO / "experiments/experiment-02-physionet-eegmmidb-upsampling-160-320/src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from calmsync_sr import features as cs                      # noqa: E402
from calmsync_sr.preprocessing import resample              # noqa: E402
from upsampling_sr import edf, preprocess as pp             # noqa: E402
from . import focus                                         # noqa: E402


def condition(x: np.ndarray, cfg: dict) -> np.ndarray:
    fs, f = cfg["dataset"]["native_fs"], cfg["filters"]
    y = x
    for hz in f["notch_hz"]:
        y = pp.notch(y, fs, hz, f["notch_q"])
    y = pp.butter_zero_phase(y, fs, "highpass", f["highpass_hz"], f["order"])
    return pp.butter_zero_phase(y, fs, "lowpass", f["lowpass_hz"], f["order"])


def to_rate(x160: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    native = cfg["dataset"]["native_fs"]
    if fs == native:
        return x160.copy()
    if fs < native:
        return resample(x160, native, fs, cfg["downsample"])
    up_cfg = {"rates": {"up": fs // native, "down": 1}, "upsampling": cfg["upsample"]}
    return pp.upsample(x160, native, up_cfg)


def features8(w: np.ndarray, cfg: dict) -> np.ndarray:
    """The eight Focus inputs for one detrended 160 Hz window (2 x 640, µV)."""
    lc = {"bands_hz": cfg["bands_hz"], "spectrum": cfg["spectrum"], "wavelet": cfg["wavelet"],
          "corrected": cfg["corrected"],
          "tracks": {"A": {"total_hz": cfg["total_hz"], "spectral_entropy_hz": cfg["total_hz"]}}}
    avail = {n: "ok" for n, *_ in cs.FEATURES}
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = cs.window_features(w, cfg["dataset"]["native_fs"], "A", lc, avail)
    except ZeroDivisionError:                       # a band with exactly zero power: window is invalid
        return np.full(len(focus.NAMES), np.nan)
    # PDF: the Focus wavelet entropy is the Fp1 value; spectral entropy is averaged over Fp1 and Fp2.
    v["spectral_entropy"], v["wavelet_entropy"] = v["spectral_entropy_avg"], v["wavelet_entropy_fp1"]
    out = np.array([v[n] for n in focus.NAMES], float)
    if min(v["alpha"], v["beta"], v["theta"]) <= 1e-12:
        out[:] = np.nan
    return out


def process_signal(x: np.ndarray, cfg: dict, rates=None) -> dict:
    """Condition one raw 160 Hz recording and cut paired windows at every rate."""
    native, w, q = cfg["dataset"]["native_fs"], cfg["windowing"], cfg["qc"]
    rates = rates or cfg["rates"]
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[0] != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite 2 x samples array")
    starts = pp.window_starts_s(x.shape[1] / native, w)
    if len(starts) == 0:
        raise ValueError("recording too short for any window")
    ref = condition(x, cfg)
    raw160 = pp.cut_windows(ref, native, starts, w["length_s"])          # before detrending, for QC
    flags = [";".join(pp.window_flags(a, native, q)) for a in raw160]
    wins = {}
    for fs in sorted(set(rates) | {native}):
        cut = pp.cut_windows(to_rate(ref, fs, cfg), fs, starts, w["length_s"])
        wins[fs] = pp.detrend_poly(cut, w["detrend_order"]).astype(np.float32)
    feats = np.stack([features8(pp.detrend_poly(a, w["detrend_order"]), cfg) for a in raw160])
    flags = [f if np.isfinite(v).all() else (f + ";invalid_features").strip(";") for f, v in zip(flags, feats)]
    return {"starts": starts, "windows": wins, "features": feats, "flags": flags}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _get(cfg: dict, rel: str) -> bytes:
    err = None
    for attempt in range(3):
        for base in cfg["dataset"]["base_urls"]:
            try:
                with urllib.request.urlopen(f"{base}/{rel}", timeout=120) as r:
                    return r.read()
            except Exception as e:  # noqa: BLE001
                err = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed for {rel}: {err}")


def download(cfg: dict, raw: Path, subjects: list[int], workers: int = 16) -> None:
    d = cfg["dataset"]
    sums = {l.split()[1]: l.split()[0] for l in _get(cfg, "SHA256SUMS.txt").decode().splitlines() if len(l.split()) == 2}
    rels = [f"S{s:03d}/S{s:03d}R{r:02d}.edf" for s in subjects for r in [d["baseline_run"], *d["task_runs"]]]

    def one(rel):
        dest = raw / rel
        if not (dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sums[rel]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob = _get(cfg, rel)
            if hashlib.sha256(blob).hexdigest() != sums[rel]:
                raise RuntimeError(f"checksum mismatch: {rel}")
            dest.write_bytes(blob)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, rels))
    print(f"{len(rels)} EDF files present and checksum-verified")


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------

def _load(raw: Path, s: int, run: int, cfg: dict) -> np.ndarray:
    x, fs, *_ = edf.read_channels(raw / f"S{s:03d}/S{s:03d}R{run:02d}.edf", cfg["dataset"]["channels"])
    if abs(fs - cfg["dataset"]["native_fs"]) > 1e-9:
        raise ValueError(f"sampling rate {fs} Hz")
    return x


def build_participant(s: int, raw: Path, work: Path, cfg: dict) -> tuple[dict, list[pd.DataFrame], list[dict]]:
    d, q, pid = cfg["dataset"], cfg["qc"], f"S{s:03d}"
    info = {"participant": pid, "status": "excluded", "reason": "", "baseline_windows": 0, "task_windows": 0,
            "zero_mad_features": ""}
    recs = []
    try:
        base = process_signal(_load(raw, s, d["baseline_run"], cfg), cfg, rates=[d["native_fs"]])
    except Exception as e:  # noqa: BLE001 (logged in the manifest)
        info["reason"] = f"baseline: {e}"
        return info, [], recs
    good = np.array([f == "" for f in base["flags"]])
    info["baseline_windows"] = int(good.sum())
    if good.sum() < q["min_baseline_windows"]:
        info["reason"] = f"only {int(good.sum())} clean baseline windows"
        return info, [], recs
    med, mad = focus.baseline_stats(base["features"][good])
    info["zero_mad_features"] = ";".join(n for n, m in zip(focus.NAMES, mad) if m <= 1e-12)
    tables, arrays = [], {fs: [] for fs in cfg["rates"]}
    row = 0
    for run in d["task_runs"]:
        rid = f"{pid}R{run:02d}"
        try:
            out = process_signal(_load(raw, s, run, cfg), cfg)
        except Exception as e:  # noqa: BLE001
            recs.append({"participant": pid, "recording": rid, "status": "excluded", "reason": str(e), "windows": 0})
            continue
        ok = np.array([f == "" for f in out["flags"]])
        score = np.full(len(ok), np.nan)
        score[ok] = focus.focus_score(out["features"][ok], med, mad)
        t = pd.DataFrame({"participant": pid, "recording": rid, "window_id": [f"{rid}_{i:03d}" for i in range(len(ok))],
                          "start_s": out["starts"], "focus": score,
                          "qc_status": [f or "ok" for f in out["flags"]], "baseline_recording": f"{pid}R{d['baseline_run']:02d}",
                          "baseline_windows": int(good.sum()), "row": -1})
        t.loc[ok, "row"] = np.arange(row, row + ok.sum())
        row += int(ok.sum())
        for i, n in enumerate(focus.NAMES):
            t[f"f_{n}"] = out["features"][:, i]
        tables.append(t)
        for fs in arrays:
            arrays[fs].append(out["windows"][fs][ok])
        recs.append({"participant": pid, "recording": rid, "status": "included", "reason": "", "windows": int(ok.sum())})
    info["task_windows"] = row
    if row < q["min_task_windows"]:
        info["reason"] = f"only {row} usable task windows"
        return info, [], recs
    info["status"] = "included"
    np.savez(work / f"{pid}.npz", **{f"x{fs}": np.concatenate(a) for fs, a in arrays.items()})
    stats = {"participant": pid, **{f"median_{n}": v for n, v in zip(focus.NAMES, med)},
             **{f"mad_{n}": v for n, v in zip(focus.NAMES, mad)}}
    (work / f"{pid}_baseline.json").write_text(json.dumps(stats))
    return info, tables, recs


def split_participants(pids: list[str], cfg: dict) -> dict[str, str]:
    order = np.random.default_rng(cfg["seed"]).permutation(sorted(pids))
    n = len(order)
    n_tr, n_va = round(cfg["split"]["train"] * n), round(cfg["split"]["val"] * n)
    return {str(p): ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, p in enumerate(order)}


def build(cfg: dict, raw: Path, work: Path, results: Path, subjects: list[int]) -> None:
    from joblib import Parallel, delayed
    work.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    out = Parallel(n_jobs=-1)(delayed(build_participant)(s, raw, work, cfg) for s in subjects)
    parts = pd.DataFrame([o[0] for o in out])
    split = split_participants(list(parts.participant[parts.status == "included"]), cfg)
    parts["split"] = parts.participant.map(split).fillna("")
    parts.to_csv(results / "participants.csv", index=False)
    pd.DataFrame([r for o in out for r in o[2]]).to_csv(results / "recordings.csv", index=False)
    labels = pd.concat([t for o in out for t in o[1]], ignore_index=True)
    labels["split"] = labels.participant.map(split)
    labels.to_csv(results / "labels.csv.gz", index=False, float_format="%.8g")
    man = labels[labels.row >= 0][["participant", "recording", "window_id", "start_s", "split", "row"]].copy()
    man["array_file"] = man.participant + ".npz"
    for fs in cfg["rates"]:
        man[f"samples_{fs}"] = int(round(fs * cfg["windowing"]["length_s"]))
    man.to_csv(results / "paired_manifest.csv.gz", index=False)
    pd.DataFrame([json.loads(p.read_text()) for p in sorted(work.glob("*_baseline.json"))]).to_csv(
        results / "baseline_statistics.csv", index=False, float_format="%.8g")
    y = labels[labels.row >= 0]
    g = y.groupby("participant").focus
    summary = {"requested": len(subjects), "included": int((parts.status == "included").sum()),
               "usable_recordings": int(y.recording.nunique()), "candidate_windows": int(len(labels)),
               "usable_windows": int(len(y)), "focus_mean": float(y.focus.mean()), "focus_sd": float(y.focus.std()),
               "focus_quantiles": {str(k): float(v) for k, v in y.focus.quantile([.05, .25, .5, .75, .95]).items()},
               "median_within_participant_sd": float(g.std().median()),
               "between_participant_sd_of_means": float(g.mean().std()),
               "split_participants": {k: sorted(p for p, v in split.items() if v == k) for k in ("train", "val", "test")},
               "split_windows": y.split.value_counts().to_dict()}
    (results / "data_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "split_participants"}, indent=1))
    # Feasibility gate: stop rather than train on labels that barely vary.
    if summary["included"] < 20 or summary["median_within_participant_sd"] < 5:
        raise SystemExit("Feasibility gate failed: too few participants or too little Focus variation")
