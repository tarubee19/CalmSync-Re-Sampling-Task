"""CalmSync Focus label (formula reference dated 5 Dec 2026, section 3.1)."""
from __future__ import annotations

import numpy as np

# name -> (LDA weight, sign flip). Flip is applied to z before the weight.
WEIGHTS = {
    "EI": (0.436, 1), "TBR": (0.367, -1), "MWI": (-0.206, -1), "alpha": (-0.206, -1),
    "beta": (-0.513, 1), "theta": (0.013, -1),
    "spectral_entropy": (0.173, 1), "wavelet_entropy": (0.153, 1),
}
NAMES = list(WEIGHTS)


def baseline_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD per column of a (windows x 8) baseline feature matrix."""
    med = np.median(features, axis=0)
    return med, np.median(np.abs(features - med), axis=0)


def robust_z(f, med, mad, clip: float = 5.0) -> np.ndarray:
    """Clipped robust z. A feature with zero MAD carries no scale, so its z is set to 0."""
    f, med, mad = np.asarray(f, float), np.asarray(med, float), np.asarray(mad, float)
    ok = mad > 1e-12
    z = np.where(ok, (f - med) / (1.4826 * np.where(ok, mad, 1.0)), 0.0)
    return np.clip(z, -clip, clip)


def focus_score(f, med, mad) -> np.ndarray:
    """100 * sigmoid(LDA) for one feature vector or a (windows x 8) matrix, columns ordered as NAMES."""
    w = np.array([WEIGHTS[n][0] for n in NAMES])
    s = np.array([WEIGHTS[n][1] for n in NAMES])
    lda = np.sum(w * s * robust_z(f, med, mad), axis=-1)
    return 100.0 / (1.0 + np.exp(-lda))
