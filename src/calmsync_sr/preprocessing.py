"""Conditioning, resampling and windowing for the sampling-rate experiment.

Order of operations (identical for every recording and every target rate):

1. Load Fp1 and Fp2 at 500 Hz, in µV, exactly as stored (FCz online reference).
2. Condition at 500 Hz (once, shared by all rates):
   a. 50 Hz notch, Q = 30, zero-phase.
   b. 0.5 Hz high-pass, Butterworth order 4, zero-phase.
   c. Track A ("as defined"): 45 Hz low-pass, Butterworth order 4, zero-phase.
      Track B ("common support"): Track A output plus a sharp linear-phase FIR
      low-pass (pass 30 Hz, stop 32 Hz, 60 dB) so every rate carries the same content.
3. Resample each conditioned signal to each target rate with
   ``scipy.signal.resample_poly`` and our own anti-alias FIR (flat to 0.8 x new
   Nyquist, >= 60 dB from the new Nyquist upwards). Never by taking every nth sample.
4. Cut 4 s windows with a 2 s step at the same start times (in seconds) at every
   rate, skipping the first and last 5 s.
5. Remove a 3rd-order polynomial from each window, per channel.

Why the CalmSync filters run at 500 Hz rather than at each target rate: a 50 Hz
notch cannot be designed at 100 Hz (50 Hz is the Nyquist frequency) and is
meaningless at 80 Hz, and a 45 Hz low-pass cannot exist at 80 Hz. Running all
filters once at the source rate keeps them identical across rates, so the
resampling step is the only thing that differs between rate conditions. The
cost is that this is not an emulation of a device that filters at its own rate
(see docs/limitations.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def notch(x: np.ndarray, fs: float, freq: float, q: float) -> np.ndarray:
    b, a = signal.iirnotch(freq, q, fs=fs)
    return signal.filtfilt(b, a, x, axis=-1)


def butter_sos(kind: str, cutoff: float, order: int, fs: float) -> np.ndarray:
    return signal.butter(order, cutoff, btype=kind, fs=fs, output="sos")


def butter_zero_phase(x: np.ndarray, fs: float, kind: str, cutoff: float, order: int) -> np.ndarray:
    return signal.sosfiltfilt(butter_sos(kind, cutoff, order, fs), x, axis=-1)


@lru_cache(maxsize=16)
def fir_lowpass(fs: float, pass_hz: float, stop_hz: float, atten_db: float) -> np.ndarray:
    """Odd-length, symmetric Kaiser FIR (unit DC gain) with -6 dB at the band centre."""
    nyq = fs / 2
    numtaps, beta = signal.kaiserord(atten_db, (stop_hz - pass_hz) / nyq)
    numtaps |= 1
    return signal.firwin(numtaps, (pass_hz + stop_hz) / 2, window=("kaiser", beta), fs=fs)


def fir_zero_phase(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply a symmetric odd-length FIR without delay (centred convolution)."""
    return signal.oaconvolve(x, h[None, :] if x.ndim == 2 else h, mode="same", axes=-1)


def condition(x: np.ndarray, fs: float, cfg: dict, track: str) -> np.ndarray:
    """Step 2: conditioning at the source rate. ``x`` is channels x samples in µV."""
    c = cfg["conditioning"]
    # Phase 3 sensitivity variant "no_notch" sets notch.enabled = false (D25); default is on.
    if c["notch"].get("enabled", True):
        y = notch(x, fs, c["notch"]["freq_hz"], c["notch"]["q"])
    else:
        y = x
    y = butter_zero_phase(y, fs, "highpass", c["highpass"]["cutoff_hz"], c["highpass"]["order"])
    y = butter_zero_phase(y, fs, "lowpass", c["lowpass_track_a"]["cutoff_hz"], c["lowpass_track_a"]["order"])
    if track == "B":
        b = c["lowpass_track_b"]
        y = fir_zero_phase(y, fir_lowpass(fs, b["pass_hz"], b["stop_hz"], b["atten_db"]))
    elif track != "A":
        raise ValueError(f"Unknown track {track!r}")
    return y


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResampleSpec:
    source_fs: int
    target_fs: int
    up: int
    down: int
    nyquist_hz: float
    passband_edge_hz: float   # flat (< 0.1 dB) up to here
    stopband_edge_hz: float   # >= atten_db from here up
    numtaps: int


@lru_cache(maxsize=16)
def anti_alias_fir(source_fs: int, target_fs: int, passband_frac: float = 0.8,
                   stopband_frac: float = 1.0, atten_db: float = 60.0) -> tuple[ResampleSpec, np.ndarray]:
    """Kaiser FIR for resample_poly, designed at the up-sampled rate source_fs*up."""
    r = Fraction(target_fs, source_fs)
    up, down = r.numerator, r.denominator
    ny = target_fs / 2
    f_pass, f_stop = passband_frac * ny, stopband_frac * ny
    fs_up = source_fs * up
    numtaps, beta = signal.kaiserord(atten_db, (f_stop - f_pass) / (fs_up / 2))
    numtaps |= 1  # odd and symmetric -> resample_poly keeps t = 0 aligned
    h = signal.firwin(numtaps, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=fs_up)
    return ResampleSpec(source_fs, target_fs, up, down, ny, f_pass, f_stop, numtaps), h


def resample(x: np.ndarray, source_fs: int, target_fs: int, aa: dict) -> np.ndarray:
    """Rational resampling with anti-aliasing. Returns ``x`` unchanged if rates match."""
    if target_fs == source_fs:
        return x.copy()
    spec, h = anti_alias_fir(source_fs, target_fs, aa["passband_edge_frac"],
                             aa["stopband_edge_frac"], aa["atten_db"])
    return signal.resample_poly(x, spec.up, spec.down, axis=-1, window=h)


def resample_spec(source_fs: int, target_fs: int, aa: dict) -> ResampleSpec | None:
    if target_fs == source_fs:
        return None
    return anti_alias_fir(source_fs, target_fs, aa["passband_edge_frac"],
                          aa["stopband_edge_frac"], aa["atten_db"])[0]


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def window_starts_s(duration_s: float, w: dict) -> np.ndarray:
    """Window start times in seconds, the same for every rate."""
    first = w["margin_s"]
    last = duration_s - w["margin_s"] - w["length_s"]
    n = int(np.floor((last - first) / w["step_s"] + 1e-9)) + 1
    return first + w["step_s"] * np.arange(max(n, 0))


def window_indices(starts_s: np.ndarray, fs: int, length_s: float) -> tuple[np.ndarray, int]:
    """Start sample of each window and the window length in samples at rate ``fs``.
    Raises if a start time or the length is not a whole number of samples."""
    starts = starts_s * fs
    n = length_s * fs
    if not np.allclose(starts, np.round(starts)) or abs(n - round(n)) > 1e-9:
        raise ValueError(f"Windows are not sample-aligned at {fs} Hz")
    return np.round(starts).astype(int), int(round(n))


def cut_windows(x: np.ndarray, fs: int, starts_s: np.ndarray, length_s: float) -> np.ndarray:
    """channels x samples -> windows x channels x samples."""
    idx, n = window_indices(starts_s, fs, length_s)
    if len(idx) and idx[-1] + n > x.shape[-1]:
        raise ValueError("Last window runs past the end of the signal")
    return np.stack([x[..., i:i + n] for i in idx]) if len(idx) else np.empty((0, *x.shape[:-1], n))


def detrend_poly(w: np.ndarray, order: int) -> np.ndarray:
    """Remove a least-squares polynomial of ``order`` from each window and channel."""
    n = w.shape[-1]
    t = np.linspace(-1, 1, n)
    v = np.vander(t, order + 1)
    flat = w.reshape(-1, n).T
    coef, *_ = np.linalg.lstsq(v, flat, rcond=None)
    return (flat - v @ coef).T.reshape(w.shape)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_channels(vhdr: Path, channels: list[str]) -> tuple[np.ndarray, int]:
    """Fp1/Fp2 in µV at the stored rate, unmodified."""
    import mne
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="error")
    missing = [c for c in channels if c not in raw.ch_names]
    if missing:
        raise ValueError(f"{vhdr.name}: channels missing {missing}")
    data = raw.get_data(picks=channels) * 1e6
    fs = raw.info["sfreq"]
    if abs(fs - round(fs)) > 1e-9:
        raise ValueError(f"Non-integer sampling rate {fs}")
    return data, int(round(fs))


def prepare(x500: np.ndarray, cfg: dict, track: str, rates: list[int]) -> dict[int, np.ndarray]:
    """Conditioned signal at every rate, for one track: {fs: channels x samples}."""
    src = cfg["source_fs"]
    y = condition(x500, src, cfg, track)
    return {fs: resample(y, src, fs, cfg["resampling"]["anti_alias"]) for fs in rates}
