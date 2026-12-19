"""Participant-level paired bootstrap (resamples participants, never windows)."""
from __future__ import annotations

import numpy as np


def paired_mae_diff(y, pa, pb, participants, n: int, seed: int) -> dict:
    """MAE(a) - MAE(b) with a 95% participant-bootstrap interval. Negative: a is better."""
    y, pa, pb, g = (np.asarray(v) for v in (y, pa, pb, participants))
    d = np.abs(pa - y) - np.abs(pb - y)
    ids = np.unique(g)
    sums = np.array([d[g == i].sum() for i in ids]); cnt = np.array([(g == i).sum() for i in ids])
    draws = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    boot = sums[draws].sum(1) / cnt[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}
