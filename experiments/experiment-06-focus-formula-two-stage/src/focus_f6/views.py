"""Model inputs for one *condition*: a set of windows, a device sampling rate, a resampling method and a processing path.

Device rate: the stored 160 Hz window (and the participant's resting windows) are resampled to ``fs`` with ``method``.
Path ``native``: features and spectra are computed at ``fs`` directly.
Path ``to160``: the ``fs`` signal is first resampled back to 160 Hz with the same method, then features and spectra are computed at 160 Hz.
Everything uses the participant's own resting windows at the same condition (a wearer's band records both at its own rate).
Labels always stay the 160 Hz Focus labels of Experiment 3.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from joblib import Parallel, delayed
from scipy import signal as sg

from .common import Bundle, L, S, dg, f3

PATHS = ("native", "to160")


def resample_any(x: np.ndarray, src: int, dst: int, method: str, cfg: dict) -> np.ndarray:
    """Resample the last axis from ``src`` to ``dst`` Hz (up or down, any rational ratio) with one of four methods."""
    if src == dst:
        return x.copy()
    fr = Fraction(dst, src); up, down = fr.numerator, fr.denominator
    ny = min(src, dst) / 2
    if method == "exp3_default":                         # Experiment 3 anti-alias FIR, edges 0.8-1.0 of the lower Nyquist, 60 dB
        aa = cfg["downsample"]; fs_up = src * up
        n, beta = sg.kaiserord(aa["atten_db"], (aa["stopband_edge_frac"] - aa["passband_edge_frac"]) * ny / (fs_up / 2))
        h = sg.firwin(n | 1, (aa["passband_edge_frac"] + aa["stopband_edge_frac"]) / 2 * ny, window=("kaiser", beta), fs=fs_up)
        return sg.resample_poly(x, up, down, axis=-1, window=h)
    if method == "polyphase_kaiser":                     # scipy default polyphase filter
        return sg.resample_poly(x, up, down, axis=-1)
    if method == "fft":                                  # ideal band-limited (Fourier) resampling
        return sg.resample(x, int(round(x.shape[-1] * dst / src)), axis=-1)
    if method == "sharp_polyphase":                      # long Kaiser FIR, cut-off at 95 % of the lower Nyquist
        n = max(up, down)
        h = sg.firwin(20 * n + 1, 0.95 / n, window=("kaiser", 9.0))
        return sg.resample_poly(x, up, down, window=h, axis=-1)
    raise ValueError(method)


def _f8(chunk: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    return np.stack([dg.features_at(w.astype(float), fs, cfg) for w in chunk])


def feat8(x: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    """The eight Focus features (f3.NAMES order) of N x 2 x T windows at ``fs``; NaN rows for invalid windows."""
    parts = np.array_split(x, max(1, min(16, len(x) // 100 + 1)))
    return np.concatenate(Parallel(n_jobs=-1)(delayed(_f8)(p, fs, cfg) for p in parts))


def spec(x: np.ndarray, fs: int, fmax: int) -> np.ndarray:
    return S.log_spectrum(x, fs, 1, fmax).reshape(len(x), -1)


class View:
    """Inputs of one condition. ``f8``/``sp[key]`` for the task windows, ``rest_f8``/``rest_sp[key]`` per participant."""

    def __init__(self, meta, y, f8, rest_f8, sp, rest_sp):
        self.meta, self.y, self.f8, self.rest_f8, self.sp, self.rest_sp = meta, np.asarray(y, np.float32), f8, rest_f8, sp, rest_sp
        self.pid = meta.participant.to_numpy()

    def stats(self):
        st = {p: f3.baseline_stats(b[np.isfinite(b).all(1)]) for p, b in self.rest_f8.items()}
        return np.stack([st[p][0] for p in self.pid]), np.stack([st[p][1] for p in self.pid])

    def z8(self) -> np.ndarray:
        med, mad = self.stats()
        return f3.robust_z(self.f8, med, mad)

    def exact(self) -> np.ndarray:
        """The Focus formula applied directly to the features of this condition (no model)."""
        med, mad = self.stats()
        return f3.focus_score(self.f8, med, mad)


def full160(bundle: Bundle, split: str, cfg: dict, fmaxes: dict, allow_test: bool = False) -> View:
    """All windows of a split at 160 Hz (features come from Experiment 5's cache when present)."""
    task, base = L.feats(bundle, split, cfg, allow_test)
    x = bundle.windows(split, 160, allow_test)
    rest = bundle.baseline(split, 160, allow_test)
    sp = {k: spec(x, 160, fm) for k, fm in fmaxes.items()}
    rsp = {k: {p: spec(w, 160, fm) for p, w in rest.items()} for k, fm in fmaxes.items()}
    return View(bundle.meta(split), bundle.y(split), task[:, 10:18], {p: b[:, 10:18] for p, b in base.items()}, sp, rsp)


def condition(bundle: Bundle, split: str, idx: np.ndarray, fs: int, method: str, path: str, cfg: dict, fmaxes: dict,
              allow_test: bool = False) -> View:
    meta = bundle.meta(split).loc[idx].reset_index(drop=True)
    x160 = bundle.windows(split, 160, allow_test)[idx].astype(np.float64)
    keep = set(meta.participant)
    rest160 = {p: w.astype(np.float64) for p, w in bundle.baseline(split, 160, allow_test).items() if p in keep}

    def cond(x):
        if fs == 160:
            return x
        d = resample_any(x, 160, fs, method, cfg)
        return resample_any(d, fs, 160, method, cfg) if path == "to160" else d
    fe = 160 if (path == "to160" or fs == 160) else fs
    task, rest = cond(x160), {p: cond(w) for p, w in rest160.items()}
    return View(meta, meta.focus.to_numpy(), feat8(task, fe, cfg), {p: feat8(w, fe, cfg) for p, w in rest.items()},
                {k: spec(task, fe, fm) for k, fm in fmaxes.items()}, {k: {p: spec(w, fe, fm) for p, w in rest.items()} for k, fm in fmaxes.items()})
