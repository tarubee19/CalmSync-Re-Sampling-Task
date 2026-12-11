"""Conditioning, anti-imaging upsampling, windowing and window QC for 160 Hz -> 320 Hz.

Order of operations (identical for every recording):

1. Load Fp1 and Fp2 at the native 160 Hz rate, in µV.
2. Condition once at 160 Hz: notch (mains), 0.5 Hz high-pass, 45 Hz low-pass, all zero-phase
   (``filtfilt`` / ``sosfiltfilt``; edge handling = scipy odd-extension padding).
3. The conditioned 160 Hz signal is the reference and is never modified afterwards.
4. Upsample a copy by 2 with ``scipy.signal.resample_poly`` and an explicit Kaiser
   anti-imaging FIR (flat to 0.8 x 80 Hz, >= 60 dB at 80 Hz and above).
5. Cut 4 s windows (2 s step, first and last 5 s skipped) at identical start times in seconds.
6. Remove a 3rd-order polynomial from every window and channel.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal


def notch(x, fs, freq, q):
    b, a = signal.iirnotch(freq, q, fs=fs)
    return signal.filtfilt(b, a, x, axis=-1)


def butter_zero_phase(x, fs, kind, cutoff, order):
    sos = signal.butter(order, cutoff, btype=kind, fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def condition(x: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    """Step 2. ``x`` is channels x samples in µV."""
    c = cfg["conditioning"]
    y = notch(x, fs, c["notch"]["freq_hz"], c["notch"]["q"])
    y = butter_zero_phase(y, fs, "highpass", c["highpass"]["cutoff_hz"], c["highpass"]["order"])
    return butter_zero_phase(y, fs, "lowpass", c["lowpass"]["cutoff_hz"], c["lowpass"]["order"])


@lru_cache(maxsize=8)
def anti_imaging_fir(source_fs: int, up: int, passband_frac: float, atten_db: float) -> np.ndarray:
    """Odd-length symmetric Kaiser FIR designed at the up-sampled rate.

    The image of the spectrum above the *source* Nyquist must be removed, so the transition band
    is [passband_frac x source Nyquist, source Nyquist].
    """
    fs_up = source_fs * up
    nyq_src = source_fs / 2
    f_pass, f_stop = passband_frac * nyq_src, nyq_src
    numtaps, beta = signal.kaiserord(atten_db, (f_stop - f_pass) / (fs_up / 2))
    numtaps |= 1
    return signal.firwin(numtaps, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=fs_up)


def upsample(x: np.ndarray, source_fs: int, cfg: dict) -> np.ndarray:
    """Step 4. Returns a new array; ``x`` is not modified."""
    r, u = cfg["rates"], cfg["upsampling"]
    h = anti_imaging_fir(source_fs, r["up"], u["passband_edge_frac_of_source_nyquist"], u["atten_db"])
    return signal.resample_poly(x, r["up"], r["down"], axis=-1, window=h, padtype=u["padtype"])


def window_starts_s(duration_s: float, w: dict) -> np.ndarray:
    first = w["margin_s"]
    last = duration_s - w["margin_s"] - w["length_s"]
    n = int(np.floor((last - first) / w["step_s"] + 1e-9)) + 1
    return first + w["step_s"] * np.arange(max(n, 0))


def window_indices(starts_s: np.ndarray, fs: int, length_s: float) -> tuple[np.ndarray, int]:
    starts = starts_s * fs
    n = length_s * fs
    if not np.allclose(starts, np.round(starts)) or abs(n - round(n)) > 1e-9:
        raise ValueError(f"Windows are not sample-aligned at {fs} Hz")
    return np.round(starts).astype(int), int(round(n))


def cut_windows(x: np.ndarray, fs: int, starts_s: np.ndarray, length_s: float) -> np.ndarray:
    idx, n = window_indices(starts_s, fs, length_s)
    if len(idx) and idx[-1] + n > x.shape[-1]:
        raise ValueError("Last window runs past the end of the signal")
    return np.stack([x[..., i:i + n] for i in idx]) if len(idx) else np.empty((0, *x.shape[:-1], n))


def detrend_poly(w: np.ndarray, order: int) -> np.ndarray:
    n = w.shape[-1]
    t = np.linspace(-1, 1, n)
    v = np.vander(t, order + 1)
    flat = w.reshape(-1, n).T
    coef, *_ = np.linalg.lstsq(v, flat, rcond=None)
    return (flat - v @ coef).T.reshape(w.shape)


def window_flags(w_raw: np.ndarray, fs: int, qc: dict) -> list[str]:
    """QC flags for one conditioned (not detrended) window, channels x samples, at the 160 Hz reference."""
    flags = []
    ptp = np.ptp(w_raw, axis=-1)
    if (ptp > qc["ptp_uv"]).any():
        flags.append("high_amplitude")
    if (np.std(w_raw, axis=-1) < qc["flat_sd_uv"]).any():
        flags.append("flat")
    run = max(2, int(round(qc["identical_run_s"] * fs)))
    for ch in w_raw:
        same = np.concatenate([[False], np.diff(ch) == 0])
        # longest run of consecutive identical values
        best = cur = 0
        for s in same:
            cur = cur + 1 if s else 0
            best = max(best, cur)
        if best + 1 >= run:
            flags.append("identical_run")
            break
    return flags


def haar_levels(fs: float, levels: int = 4) -> list[dict]:
    """Physical frequency range of each Haar level for a window sampled at ``fs`` (nominal dyadic split)."""
    rows = [{"fs": int(fs), "set": f"A{levels}", "low_hz": 0.0, "high_hz": fs / 2 ** (levels + 1)}]
    for j in range(levels, 0, -1):
        rows.append({"fs": int(fs), "set": f"D{j}", "low_hz": fs / 2 ** (j + 1), "high_hz": fs / 2 ** j})
    return rows
