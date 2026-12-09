"""Agreement statistics and the pre-registered stability classification (Phase 3).

Everything here is pure (arrays and data frames in, numbers out) so it can be tested on
synthetic data. Rules and thresholds: docs/phase3_analysis_plan.md, configs/phase3.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Paired metrics
# ---------------------------------------------------------------------------

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Lin's concordance correlation coefficient (population moments)."""
    if len(a) < 3:
        return np.nan
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = np.mean((a - ma) * (b - mb))
    den = va + vb + (ma - mb) ** 2
    return float(2 * cov / den) if den > 0 else np.nan


def paired(ref: np.ndarray, tgt: np.ndarray, log_scale: bool, rel_ok: bool) -> dict:
    """Agreement of ``tgt`` with ``ref`` (same items). Raw-scale and analysis-scale metrics.

    Analysis scale = natural log for log-scale features, raw otherwise. Relative change is the
    geometric mean of tgt/ref minus one, only when ``rel_ok`` and all values are positive.
    """
    ref = np.asarray(ref, float)
    tgt = np.asarray(tgt, float)
    m = np.isfinite(ref) & np.isfinite(tgt)
    ref, tgt = ref[m], tgt[m]
    out = {"n": int(m.sum())}
    if out["n"] == 0:
        return out
    d = tgt - ref
    out.update(bias_raw=float(d.mean()), mae_raw=float(np.abs(d).mean()),
               pearson_raw=_corr(ref, tgt), spearman=_spearman(ref, tgt))
    positive = bool((ref > 0).all() and (tgt > 0).all())
    if rel_ok and positive:
        lr = np.log(tgt / ref)
        out["rel_change_pct"] = float(np.expm1(lr.mean()) * 100)
        out["rel_mae_pct"] = float(np.expm1(np.abs(lr).mean()) * 100)
    if log_scale and positive:
        a, b = np.log(ref), np.log(tgt)
    elif log_scale:
        return {**out, "error": "non-positive values on a log-scale feature"}
    else:
        a, b = ref, tgt
    da = b - a
    sd = float(da.std(ddof=1)) if len(da) > 1 else np.nan
    out.update(scale="log" if log_scale else "raw", bias=float(da.mean()), mae=float(np.abs(da).mean()),
               sd_diff=sd, loa_low=float(da.mean() - 1.96 * sd), loa_high=float(da.mean() + 1.96 * sd),
               pearson=_corr(a, b), ccc=ccc(a, b),
               ref_sd=float(a.std(ddof=1)) if len(a) > 1 else np.nan, ref_mean=float(a.mean()))
    out["std_bias"] = abs(out["bias"]) / out["ref_sd"] if out["ref_sd"] and out["ref_sd"] > 0 else np.nan
    return out


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(r_rec: float, rho_rec: float, r_win: float, std_bias: float, rel_bias: float | None,
             crit: dict) -> tuple[str, str]:
    """Pre-registered rule. ``rel_bias`` is |ratio - 1| (fraction) or None when not applicable.
    Missing (NaN) criteria count as failing. Returns (class, reasons)."""
    s, g = crit["stable"], crit["degraded"]

    def lt(v, t):  # strictly below, NaN counts as below
        return not np.isfinite(v) or v < t

    deg = []
    if lt(r_rec, g["r_rec_below"]):
        deg.append(f"r_rec<{g['r_rec_below']}")
    if lt(rho_rec, g["rho_rec_below"]):
        deg.append(f"rho_rec<{g['rho_rec_below']}")
    if lt(r_win, g["r_win_below"]):
        deg.append(f"r_win<{g['r_win_below']}")
    if deg:
        return "degraded", ";".join(deg)
    why = []
    prec = (lt(r_rec, s["r_rec_min"]) or lt(rho_rec, s["rho_rec_min"]) or lt(r_win, s["r_win_min"]))
    if prec:
        why.append("moderate_precision")
    biased = (not np.isfinite(std_bias) or std_bias >= s["std_bias_max"]
              or (rel_bias is not None and (not np.isfinite(rel_bias) or rel_bias >= s["rel_bias_max"])))
    if biased:
        why.append("systematic_bias")
    return ("changed", ";".join(why)) if why else ("stable", "")


def threshold_values(crit: dict) -> dict[str, list[float]]:
    s, g = crit["stable"], crit["degraded"]
    return {"r_rec": [s["r_rec_min"], g["r_rec_below"]], "rho_rec": [s["rho_rec_min"], g["rho_rec_below"]],
            "r_win": [s["r_win_min"], g["r_win_below"]], "std_bias": [s["std_bias_max"]],
            "rel_bias": [s["rel_bias_max"]]}


def near_threshold(cis: dict[str, tuple[float, float]], crit: dict) -> str:
    """Criteria whose 95 % interval contains one of their thresholds."""
    hits = []
    for k, ts in threshold_values(crit).items():
        lo, hi = cis.get(k, (np.nan, np.nan))
        if np.isfinite(lo) and np.isfinite(hi) and any(lo <= t <= hi for t in ts):
            hits.append(k)
    return ";".join(hits)


# ---------------------------------------------------------------------------
# Recording-level criteria with participant-clustered bootstrap
# ---------------------------------------------------------------------------

def criteria(rec: pd.DataFrame, log_scale: bool, rel_ok: bool) -> dict:
    """Classification inputs from one cell's recording table.

    ``rec`` columns: participant, ref, tgt (recording means), r_win (within-recording r).
    """
    p = paired(rec.ref.to_numpy(), rec.tgt.to_numpy(), log_scale, rel_ok)
    rel = None
    if log_scale:
        rel = abs(np.expm1(p.get("bias", np.nan)))
    return {"r_rec": p.get("pearson", np.nan), "rho_rec": p.get("spearman", np.nan),
            "r_win": float(np.nanmedian(rec.r_win)) if rec.r_win.notna().any() else np.nan,
            "std_bias": p.get("std_bias", np.nan), "rel_bias": rel, "paired": p}


def bootstrap_criteria(rec: pd.DataFrame, log_scale: bool, rel_ok: bool, n: int, seed: int,
                       ci: float = 0.95) -> dict[str, tuple[float, float]]:
    """Participant-clustered percentile intervals for the classification inputs and bias."""
    rng = np.random.default_rng(seed)
    parts = rec.participant.unique()
    groups = {k: g for k, g in rec.groupby("participant")}
    keys = ["r_rec", "rho_rec", "r_win", "std_bias", "rel_bias", "bias", "ccc"]
    vals = {k: [] for k in keys}
    for _ in range(n):
        pick = rng.choice(parts, size=len(parts), replace=True)
        b = pd.concat([groups[q] for q in pick], ignore_index=True)
        c = criteria(b, log_scale, rel_ok)
        for k in keys[:5]:
            vals[k].append(np.nan if c[k] is None else c[k])
        vals["bias"].append(c["paired"].get("bias", np.nan))
        vals["ccc"].append(c["paired"].get("ccc", np.nan))
    a = (1 - ci) / 2
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if len(v) else (np.nan, np.nan)
    return out
