"""CalmSync individual features, per 4 s window, from Fp1 and Fp2.

Definitions follow "CalmSync formula reference: every metric and every building
block" section 2. Where that document is silent, the choice
made here is stated in the docstring and in docs/feature_definitions.md.

Units: band powers are µV² (Welch PSD in µV²/Hz integrated over Hz). Logarithms
are natural. Ratios are unitless.

Two tracks:
* A "as_defined": bands and totals exactly as documented (total 0.5-45 Hz).
* B "common_support": the same formulas restricted to 0.5-30 Hz, which every
  rate down to 80 Hz carries unchanged. Gamma and βc do not exist in Track B.
  Wavelet entropy in Track B is a frequency-defined proxy (fixed physical bands),
  not CalmSync's definition.

Availability is decided by rules, not by whether a number can be produced:
see ``availability``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy import signal, stats

FEATURES = [
    # name, kind, track A max frequency need, description
    ("delta", "band", "delta"), ("theta", "band", "theta"), ("alpha", "band", "alpha"),
    ("beta", "band", "beta"), ("low_beta", "band", "low_beta"), ("high_beta", "band", "high_beta"),
    ("gamma", "band", "gamma"),
    ("rel_delta", "relative", "total"), ("rel_theta", "relative", "total"),
    ("rel_alpha_avg", "relative", "total"),
    ("EI", "ratio", "beta"), ("TBR", "ratio", "beta"), ("arousal", "ratio", "beta"),
    ("MWI", "ratio", "total"), ("fatigue", "ratio", "beta"), ("alpha_share", "ratio", "beta"),
    ("theta_alpha", "ratio", "alpha"), ("low_high_beta", "ratio", "high_beta"),
    ("high_beta_share", "ratio", "total"), ("stress_index", "ratio", "beta"),
    ("FAA", "asymmetry", "alpha"),
    ("spectral_entropy_fp1", "entropy", "total"), ("spectral_entropy_avg", "entropy", "total"),
    ("wavelet_entropy_fp1", "wavelet", "signal"), ("wavelet_entropy_avg", "wavelet", "signal"),
    ("rms_avg", "time", "signal"), ("kurtosis_avg", "time", "signal"), ("kurtosis_fp1", "time", "signal"),
    ("hjorth_complexity_avg", "time", "signal"),
    ("coh_theta", "coherence", "theta"), ("coh_alpha", "coherence", "alpha"), ("coh_beta", "coherence", "beta"),
    ("theta_c", "corrected", "theta"), ("beta_c", "corrected", "gamma"),
]
SESSION_LEVEL_UNAVAILABLE = ["res_theta", "rTR_theta", "rTR_alpha"]
TRACK_B_EXCLUDED = {"gamma", "beta_c"}


# ---------------------------------------------------------------------------
# Availability rules
# ---------------------------------------------------------------------------

def _upper(name_need: str, track: str, cfg: dict) -> float | None:
    if name_need == "total":
        return cfg["tracks"][track]["total_hz"][1]
    if name_need == "signal":
        return None
    return cfg["bands_hz"][name_need][1]


def availability(fs: int, track: str, cfg: dict, spec) -> pd.DataFrame:
    """Status of every feature at one rate and track.

    Statuses
    --------
    ok                         computed as defined; all needed frequencies in the flat passband
    attenuated_near_nyquist    needed frequencies are below Nyquist but above the anti-alias
                               passband edge (0.8 x Nyquist): computed, values attenuated
    bandwidth_reduced          time-domain feature whose input bandwidth is narrower than at
                               500 Hz (anti-alias filter below the 45 Hz conditioning edge)
    level_mapping_differs      Haar levels cover different frequencies at each rate
    unavailable_above_nyquist  a needed frequency is at or above Nyquist: not computed
    not_defined_in_track       excluded from Track B by design (gamma, βc)
    """
    rows = []
    ny = fs / 2
    edge = spec.passband_edge_hz if spec is not None else ny
    signal_bw = (cfg["conditioning"]["lowpass_track_a"]["cutoff_hz"] if track == "A"
                 else cfg["conditioning"]["lowpass_track_b"]["stop_hz"])
    for name, kind, need in FEATURES:
        if track == "B" and name in TRACK_B_EXCLUDED:
            status, reason = "not_defined_in_track", "Track B is limited to 0.5-30 Hz"
        elif kind == "wavelet":
            if track == "A":
                status, reason = "level_mapping_differs", "4-level Haar bands scale with fs"
            else:
                status, reason = ("ok" if 30 <= edge else "attenuated_near_nyquist",
                                  "fixed physical bands 0.5-30 Hz (proxy)")
        elif need == "signal":
            status, reason = (("bandwidth_reduced", f"anti-alias edge {edge:.1f} Hz < {signal_bw} Hz")
                              if spec is not None and edge < signal_bw else ("ok", ""))
        else:
            hi = _upper(need, track, cfg)
            if hi >= ny:
                status, reason = "unavailable_above_nyquist", f"needs {hi} Hz, Nyquist {ny} Hz"
            elif hi > edge:
                status, reason = "attenuated_near_nyquist", f"needs {hi} Hz, flat to {edge:.1f} Hz"
            else:
                status, reason = "ok", ""
        rows.append({"fs": fs, "track": track, "feature": name, "status": status, "reason": reason})
    for name in SESSION_LEVEL_UNAVAILABLE:
        rows.append({"fs": fs, "track": track, "feature": name,
                     "status": "unavailable_no_post_task_rest",
                     "reason": "needs rest recorded after the session; ds004148 has none"})
    return pd.DataFrame(rows)


COMPUTED = {"ok", "attenuated_near_nyquist", "bandwidth_reduced", "level_mapping_differs"}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def welch_psd(x: np.ndarray, fs: int, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    sp = cfg["spectrum"]
    nper = int(round(sp["welch_segment_s"] * fs))
    return signal.welch(x, fs=fs, window=sp["welch_window"], nperseg=nper,
                        noverlap=int(round(nper * sp["welch_overlap"])), axis=-1)


def band_power(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Trapezoid integral of the PSD over bins with lo <= f <= hi (inclusive edges)."""
    m = (f >= lo) & (f <= hi)
    if m.sum() < 2:
        return np.full(p.shape[:-1], np.nan)
    return np.trapezoid(p[..., m], f[m], axis=-1)


def spectral_entropy(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Shannon entropy of the normalised PSD over bins lo <= f <= hi, divided by log2(#bins)."""
    m = (f >= lo) & (f <= hi)
    q = p[..., m]
    q = q / q.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(q > 0, q * np.log2(q), 0.0), axis=-1)
    return h / np.log2(m.sum())


def wavelet_entropy(x: np.ndarray, levels: int, family: str = "haar") -> np.ndarray:
    """Entropy of relative energy over the coefficient sets A_L, D_L..D_1, divided by
    log2(L + 1). Including the approximation is a choice (the PDF is silent)."""
    out = []
    for ch in np.atleast_2d(x):
        e = np.array([np.sum(c ** 2) for c in pywt.wavedec(ch, family, level=levels)])
        q = e / e.sum()
        q = q[q > 0]
        out.append(-np.sum(q * np.log2(q)) / np.log2(levels + 1))
    return np.array(out)


def band_energy_entropy(f: np.ndarray, p: np.ndarray, bands: list[list[float]]) -> np.ndarray:
    """Track B wavelet-entropy proxy: entropy of relative PSD energy in fixed physical bands."""
    e = np.stack([band_power(f, p, lo, hi) for lo, hi in bands], axis=-1)
    q = e / e.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(q > 0, q * np.log2(q), 0.0), axis=-1)
    return h / np.log2(len(bands))


def hjorth_complexity(x: np.ndarray) -> np.ndarray:
    """mobility(dx)/mobility(x), mobility = sqrt(var(dx)/var(x)); dx = first difference.
    The ratio does not depend on whether the derivative is per sample or per second."""
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    mob_x = np.sqrt(np.var(dx, axis=-1) / np.var(x, axis=-1))
    mob_dx = np.sqrt(np.var(ddx, axis=-1) / np.var(dx, axis=-1))
    return mob_dx / mob_x


def band_coherence(x1: np.ndarray, x2: np.ndarray, fs: int, cfg: dict, lo: float, hi: float) -> float:
    """Mean magnitude-squared coherence Fp1-Fp2 over bins lo <= f <= hi (Welch, same settings)."""
    sp = cfg["spectrum"]
    nper = int(round(sp["welch_segment_s"] * fs))
    f, c = signal.coherence(x1, x2, fs=fs, window=sp["welch_window"], nperseg=nper,
                            noverlap=int(round(nper * sp["welch_overlap"])))
    m = (f >= lo) & (f <= hi)
    return float(np.mean(c[m]))


# ---------------------------------------------------------------------------
# One window
# ---------------------------------------------------------------------------

def window_features(w: np.ndarray, fs: int, track: str, cfg: dict, avail: dict[str, str]) -> dict:
    """All features for one window. ``w`` is 2 x samples (Fp1, Fp2), detrended, µV.
    Features whose status is not computable are returned as NaN."""
    b = cfg["bands_hz"]
    tr = cfg["tracks"][track]
    f, p = welch_psd(w, fs, cfg)
    bp = {k: band_power(f, p, *b[k]) for k in b}          # per channel
    avg = {k: float(np.mean(v)) for k, v in bp.items()}   # avg over Fp1, Fp2
    total = band_power(f, p, *tr["total_hz"])              # per channel

    def rel(k):
        return float(np.mean(bp[k] / total))

    v = {
        "delta": avg["delta"], "theta": avg["theta"], "alpha": avg["alpha"], "beta": avg["beta"],
        "low_beta": avg["low_beta"], "high_beta": avg["high_beta"], "gamma": avg["gamma"],
        "rel_delta": rel("delta"), "rel_theta": rel("theta"),
        # PDF: α / (δ+θ+α+β_low+β_high+γ) per channel, then averaged. With bins at the band
        # edges this sum equals the trapezoid total over 0.5-45 Hz (Track A); in Track B the
        # denominator is the 0.5-30 Hz total.
        "rel_alpha_avg": rel("alpha"),
        "EI": avg["beta"] / (avg["alpha"] + avg["theta"]),
        "TBR": avg["theta"] / avg["beta"],
        "arousal": avg["beta"] / avg["theta"],
        "MWI": rel("theta") / rel("alpha"),
        "fatigue": (avg["theta"] + avg["alpha"]) / avg["beta"],
        "alpha_share": avg["alpha"] / (avg["theta"] + avg["alpha"] + avg["beta"]),
        "theta_alpha": avg["theta"] / avg["alpha"],
        "low_high_beta": avg["low_beta"] / avg["high_beta"],
        "high_beta_share": rel("high_beta"),
        "stress_index": avg["beta"] / avg["alpha"],
        "FAA": float(np.log(bp["alpha"][1]) - np.log(bp["alpha"][0])),
    }
    se = spectral_entropy(f, p, *tr["spectral_entropy_hz"])
    v["spectral_entropy_fp1"], v["spectral_entropy_avg"] = float(se[0]), float(se.mean())
    if track == "A":
        we = wavelet_entropy(w, cfg["wavelet"]["levels"], cfg["wavelet"]["family"])
    else:
        we = band_energy_entropy(f, p, tr["fixed_wavelet_bands_hz"])
    v["wavelet_entropy_fp1"], v["wavelet_entropy_avg"] = float(we[0]), float(we.mean())
    v["rms_avg"] = float(np.mean(np.sqrt(np.mean(w ** 2, axis=-1))))
    k = stats.kurtosis(w, axis=-1, fisher=True, bias=True)
    v["kurtosis_avg"], v["kurtosis_fp1"] = float(k.mean()), float(k[0])
    v["hjorth_complexity_avg"] = float(hjorth_complexity(w).mean())
    for name, band in (("coh_theta", "theta"), ("coh_alpha", "alpha"), ("coh_beta", "beta")):
        v[name] = band_coherence(w[0], w[1], fs, cfg, *b[band])
    c = cfg["corrected"]
    v["theta_c"] = float(np.log(avg["theta"]) - c["theta"]["delta_coef"] * np.log(avg["delta"]))
    v["beta_c"] = float(np.log(avg["beta"]) - c["beta"]["delta_coef"] * np.log(avg["delta"])
                        - c["beta"]["gamma_coef"] * (np.log(avg["gamma"])
                                                     - c["beta"]["gamma_delta_coef"] * np.log(avg["delta"])))
    out = {}
    for name, *_ in FEATURES:
        out[name] = v[name] if avail.get(name) in COMPUTED else np.nan
    for name in SESSION_LEVEL_UNAVAILABLE:
        out[name] = np.nan
    return out
