"""Download, verify, quality-check and process the recordings; write window-level features.

Everything CalmSync-specific is delegated to ``calmsync_sr.features.window_features`` (Experiment 1,
unchanged) so the feature definitions are the validated ones.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import yaml
from scipy import signal

from calmsync_sr import features as cs
from . import edf, preprocess as pp


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def legacy_cfg(cfg: dict) -> dict:
    """Map this experiment's single set of definitions onto the structure ``calmsync_sr.features`` expects.
    The legacy key "A" is just its name for the original CalmSync definitions; there is no second set."""
    return {"bands_hz": cfg["bands_hz"], "spectrum": cfg["spectrum"], "wavelet": cfg["wavelet"],
            "corrected": cfg["corrected"],
            "tracks": {"A": {"total_hz": cfg["total_hz"], "spectral_entropy_hz": cfg["spectral_entropy_hz"]}}}


def feature_status(fs: int, cfg: dict) -> dict[str, str]:
    """Status of every feature at ``fs``: computed if every frequency it needs is below Nyquist."""
    ny = fs / 2
    out = {}
    for name, kind, need in cs.FEATURES:
        if kind == "wavelet":
            out[name] = "level_mapping_differs"          # Haar levels cover different Hz at each rate
        elif need == "signal":
            out[name] = "ok"
        else:
            hi = cfg["total_hz"][1] if need == "total" else cfg["bands_hz"][need][1]
            out[name] = "ok" if hi < ny else "unavailable_above_nyquist"
    for name in cs.SESSION_LEVEL_UNAVAILABLE:
        out[name] = "unavailable_no_post_task_rest"
    return out


FEATURE_NAMES = [n for n, *_ in cs.FEATURES] + cs.SESSION_LEVEL_UNAVAILABLE
WAVELET_SETS = ["A4", "D4", "D3", "D2", "D1"]


def wavelet_energy_fractions(w: np.ndarray, levels: int, family: str) -> np.ndarray:
    """Relative energy of A_L, D_L..D_1 averaged over channels (diagnostic for the explanation only)."""
    fr = []
    for ch in w:
        e = np.array([np.sum(c ** 2) for c in pywt.wavedec(ch, family, level=levels)])
        fr.append(e / e.sum())
    return np.mean(fr, axis=0)


# ---------------------------------------------------------------------------
# One recording
# ---------------------------------------------------------------------------

def process_recording(x160: np.ndarray, cfg: dict, subject: str) -> tuple[pd.DataFrame, dict]:
    """Paired window features at 160 and 320 Hz for one recording (channels x samples, µV, 160 Hz)."""
    fs0, fs1 = cfg["rates"]["reference_hz"], cfg["rates"]["upsampled_hz"]
    lc = legacy_cfg(cfg)
    ref = pp.condition(x160, fs0, cfg)                   # reference conditioned signal (never modified later)
    ref_copy = ref.copy()
    up = pp.upsample(ref, fs0, cfg)
    assert np.array_equal(ref, ref_copy), "160 Hz reference was modified"
    dur = x160.shape[-1] / fs0
    if up.shape[-1] != cfg["rates"]["up"] * ref.shape[-1]:
        raise ValueError("320 Hz signal does not have exactly twice the samples")
    w = cfg["windowing"]
    starts = pp.window_starts_s(dur, w)
    if len(starts) == 0:
        raise ValueError("recording too short for any window")
    w0 = pp.cut_windows(ref, fs0, starts, w["length_s"])
    w1 = pp.cut_windows(up, fs1, starts, w["length_s"])
    flags = [pp.window_flags(a, fs0, cfg["window_qc"]) for a in w0]
    d0, d1 = pp.detrend_poly(w0, w["detrend_order"]), pp.detrend_poly(w1, w["detrend_order"])
    st = {fs0: feature_status(fs0, cfg), fs1: feature_status(fs1, cfg)}
    rows = []
    for i, s in enumerate(starts):
        for fs, wd in ((fs0, d0[i]), (fs1, d1[i])):
            v = cs.window_features(wd, fs, "A", lc, st[fs])
            diag = wavelet_energy_fractions(wd, cfg["wavelet"]["levels"], cfg["wavelet"]["family"])
            rows.append({"subject": subject, "window": i, "start_s": float(s), "fs": fs,
                         "n_samples": wd.shape[-1], "qc_flags": ";".join(flags[i]), **v,
                         **{f"diag_we_{k}": float(x) for k, x in zip(WAVELET_SETS, diag)}})
    info = {"subject": subject, "duration_s": dur, "n_windows": len(starts),
            "n_flagged_windows": int(sum(bool(f) for f in flags)),
            "n_samples_160": int(ref.shape[-1]), "n_samples_320": int(up.shape[-1])}
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------------------
# Recording-level checks
# ---------------------------------------------------------------------------

def mains_check(x: np.ndarray, fs: float) -> dict:
    """Spectral peak at 50 and 60 Hz relative to the neighbouring bins (ratio of PSD, median over channels)."""
    f, p = signal.welch(x, fs=fs, nperseg=int(4 * fs), axis=-1)
    def ratio(c):
        pk = (f >= c - 1) & (f <= c + 1)
        fl = ((f >= c - 5) & (f <= c - 2)) | ((f >= c + 2) & (f <= c + 5))
        return float(np.median(p[:, pk].mean(-1) / p[:, fl].mean(-1)))
    return {"mains50_ratio": ratio(50.0), "mains60_ratio": ratio(60.0)}


def inspect_recording(path: Path, cfg: dict) -> dict:
    """Metadata and integrity checks for one EDF. Never raises for a bad file: reports the reason."""
    d = cfg["dataset"]
    out = {"file": Path(path).name, "ok": False, "reason": ""}
    try:
        x, fs, h, mapping = edf.read_channels(path, d["channels"])
    except Exception as e:                                # noqa: BLE001 (reported, not hidden)
        out["reason"] = f"read_error: {e}"
        return out
    out.update(fs=fs, n_signals=h.n_signals, duration_s=float(x.shape[-1] / fs), edf_duration_s=h.duration_s,
               labels_used=json.dumps(mapping), dims=";".join(sorted({h.dimensions[i] for i in range(h.n_signals)
                                                                       if h.labels[i] in mapping.values()})),
               start_date=h.start_date, start_time=h.start_time,
               sd_fp1_uv=float(x[0].std()), sd_fp2_uv=float(x[1].std()),
               ptp_fp1_uv=float(np.ptp(x[0])), ptp_fp2_uv=float(np.ptp(x[1])),
               all_finite=bool(np.isfinite(x).all()), **mains_check(x, fs))
    problems = []
    if abs(fs - d["expected_fs"]) > 1e-9:
        problems.append(f"sampling rate {fs} != {d['expected_fs']}")
    if h.n_signals != d["expected_total_signals"]:
        problems.append(f"{h.n_signals} signals != {d['expected_total_signals']}")
    if out["duration_s"] < d["min_duration_s"]:
        problems.append(f"duration {out['duration_s']:.1f} s < {d['min_duration_s']} s")
    if not out["all_finite"]:
        problems.append("non-finite samples")
    if min(out["sd_fp1_uv"], out["sd_fp2_uv"]) < cfg["window_qc"]["flat_sd_uv"] and cfg["recording_qc"]["exclude_if_flat"]:
        problems.append("flat channel")
    out["ok"], out["reason"] = (not problems), "; ".join(problems)
    return out


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _get(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:                                  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))


def sha256_keys(cfg: dict) -> dict[str, str]:
    txt = _get(cfg["dataset"]["base_url"] + "/SHA256SUMS.txt").decode()
    return {l.split()[1]: l.split()[0] for l in txt.splitlines() if len(l.split()) == 2}


def recording_name(subject: int, run: int) -> str:
    return f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"


def fetch(rel: str, dest_root: Path, cfg: dict, keys: dict[str, str]) -> tuple[Path, dict]:
    dest = dest_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(_get(f"{cfg['dataset']['base_url']}/{rel}"))
    h = hashlib.sha256(dest.read_bytes()).hexdigest()
    exp = keys.get(rel)
    return dest, {"sha256": h, "expected_sha256": exp, "checksum_ok": (exp == h) if exp else None,
                  "size_bytes": dest.stat().st_size}


# ---------------------------------------------------------------------------
# Whole cohort
# ---------------------------------------------------------------------------

def run_extract(cfg: dict, raw_dir: Path, out_csv: Path, manifest_dir: Path, subjects: list[int],
                keys: dict[str, str] | None = None, log=print) -> dict:
    """Process every requested participant. Nothing is dropped silently: every participant ends up in
    the manifest as ``included`` or ``excluded`` with a reason."""
    d = cfg["dataset"]
    keys = keys if keys is not None else sha256_keys(cfg)
    manifest, frames, infos = [], [], []
    for s in subjects:
        rel = recording_name(s, d["run"])
        row = {"participant": f"S{s:03d}", "run": d["run"], "file": rel, "status": "excluded", "reason": ""}
        try:
            path, chk = fetch(rel, raw_dir, cfg, keys)
            row.update(chk)
            if chk["checksum_ok"] is False:
                row["reason"] = "checksum mismatch"
                manifest.append(row); continue
            ins = inspect_recording(path, cfg)
            row.update({k: v for k, v in ins.items() if k not in ("file", "ok", "reason")})
            if not ins["ok"]:
                row["reason"] = ins["reason"]
                manifest.append(row); continue
            x, fs, *_ = edf.read_channels(path, d["channels"])
            df, info = process_recording(x, cfg, f"S{s:03d}")
            frac = info["n_flagged_windows"] / info["n_windows"]
            row.update(n_windows=info["n_windows"], n_flagged_windows=info["n_flagged_windows"],
                       flagged_fraction=frac)
            if frac > cfg["recording_qc"]["exclude_if_flagged_window_frac"]:
                row["reason"] = f"{frac:.0%} of windows flagged"
                manifest.append(row); continue
            row["status"] = "included"
            frames.append(df); infos.append(info)
        except Exception as e:                              # noqa: BLE001 (logged, never silent)
            row["reason"] = f"{type(e).__name__}: {e}"
        manifest.append(row)
        log(f"{row['participant']}: {row['status']} {row['reason']}")
    man = pd.DataFrame(manifest)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    man.to_csv(manifest_dir / "recordings_manifest.csv", index=False)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    wf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    wf.to_csv(out_csv, index=False, float_format="%.10g")
    return {"requested": len(subjects), "included": int((man.status == "included").sum()),
            "excluded": int((man.status == "excluded").sum()),
            "windows_per_rate": int(len(wf) // 2) if len(wf) else 0}
