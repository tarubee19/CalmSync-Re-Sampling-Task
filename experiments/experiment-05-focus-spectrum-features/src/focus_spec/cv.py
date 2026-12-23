"""Part C (160 Hz only): is the Part B lead real? Participant-grouped cross-validation on train + validation participants only.

Why: Part B used a single 10-participant validation set to choose and a single 9-participant test set to look. One or two unusual people
can decide such a comparison. Here the 55 train + validation participants are split into K folds *by participant*. Every participant is
predicted by a model that never saw them, so each variant gets 55 out-of-fold participant errors. The 9 test participants are not used
for any decision. After the CV winner is chosen, 3 seeds of that variant are trained once and averaged ("seed averaging") and the
test set is looked at once more, descriptively.
Inputs are the Part B features plus new variants: extra non-formula features (relative powers, Hjorth complexity, coherence, FAA,
kurtosis, corrected theta/beta) and short calibrations that use only the first k resting windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ladder as L, spectral as S
from .common import Bundle, ev3, paired_mae_diff

# (name, kind, reducer, reason)
CV_VARIANTS = [
    ("spectrum", "spectrum", "none", "Reference from Part A/B: full log spectrum, calibrated"),
    ("bands", "bands", "none", "Band powers only (16 inputs)"),
    ("bands_entropy", "bands_entropy", "none", "Band powers + the two entropies: the Part B lead on test"),
    ("bands_ext", "bands_ext", "none", "Band powers + entropies + 14 extra non-formula features (relative powers, Hjorth complexity, coherence, FAA, kurtosis, corrected theta/beta)"),
    ("spectrum_all", "spectrum_all", "none", "Spectrum + band powers + entropies"),
    ("spectrum+pls16", "spectrum", "pls16", "Spectrum compressed by PLS (directions that predict Focus)"),
    ("spectrum+pca40", "spectrum", "pca40", "Spectrum compressed by PCA (40 components)"),
    ("bands_entropy_rz", "bands_entropy_rz", "none", "bands_entropy where the calibration is the formula's own style: each value is scaled by the person's resting median and spread (robust z-score), so the model sees how unusual this window is for this person"),
    ("bands_ext_rz", "bands_ext_rz", "none", "bands_ext with the same per-person robust z-score calibration"),
    ("spectrum_rz", "spectrum_rz", "none", "Full spectrum with a per-bin z-score against the person's resting spectrum (mean and spread)"),
    ("bands_ext_rz_cal15", "bands_ext_rz@15", "none", "bands_ext_rz calibrated on only the first 15 resting windows"),
    ("bands_entropy_cal15", "bands_entropy@15", "none", "bands_entropy with a shorter calibration: first 15 resting windows (about 32 s)"),
    ("bands_entropy_cal8", "bands_entropy@8", "none", "bands_entropy with a very short calibration: first 8 resting windows (about 18 s)"),
    ("bands_ext_cal15", "bands_ext@15", "none", "bands_ext with the first 15 resting windows"),
]
WHY = {v[0]: v[3] for v in CV_VARIANTS}
for n, kind, red, why in CV_VARIANTS:
    L.INFO.setdefault(n, (n, kind, red, "cv", False, why))


def folds(pids: list[str], k: int, seed: int) -> list[list[str]]:
    p = sorted(pids); rng = np.random.default_rng(seed); rng.shuffle(p)
    return [p[i::k] for i in range(k)]


def load(bundle: Bundle, cfg: dict, kind: str):
    """Inputs, labels and participants for train + val together (test participants are never loaded)."""
    xs = [L.raw_inputs(bundle, s, cfg, kind) for s in ("train", "val")]
    y = np.concatenate([bundle.y("train"), bundle.y("val")])
    pid = np.concatenate([bundle.meta("train").participant.to_numpy(), bundle.meta("val").participant.to_numpy()])
    return np.concatenate(xs), y, pid


def best_lr(out_b: Path, name: str, default: float = 1e-3) -> float:
    f = out_b / "selection.json"
    if f.exists():
        for v in json.loads(f.read_text())["variants"]:
            if v["variant"] == name:
                return float(v["lr"])
    return default


def run_cv(bundle: Bundle, cfg: dict, out: Path, out_b: Path, log=print) -> pd.DataFrame:
    c = cfg["part_c"]
    cache = out / "cv_predictions.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for name, kind, reducer, _ in CV_VARIANTS:
        x, y, pid = load(bundle, cfg, kind)
        lr = best_lr(out_b, name)
        fl = folds(sorted(set(pid)), c["folds"], c["seed"])
        for fi, held in enumerate(fl):
            tr_p = [p for p in sorted(set(pid)) if p not in set(held)]
            rng = np.random.default_rng(c["seed"] + fi)
            inner = set(rng.choice(tr_p, max(2, int(round(len(tr_p) * c["inner_val_fraction"]))), replace=False))
            m_te = np.isin(pid, held); m_va = np.isin(pid, list(inner)); m_tr = ~m_te & ~m_va
            prep = L.LPrep(x[m_tr], y[m_tr], reducer)
            net, _, _ = S.fit({"seed": c["seed"] + fi, "lr": lr}, prep(x[m_tr]), y[m_tr], prep(x[m_va]), y[m_va], cfg, lambda *_: None)
            p = S.predict(net, prep(x[m_te]))
            rows.append(pd.DataFrame({"variant": name, "row": np.flatnonzero(m_te), "fold": fi, "participant": pid[m_te], "focus": y[m_te], "pred": p}))
            log(f"cv {name} fold {fi}: MAE {np.mean(np.abs(p - y[m_te])):.2f}")
    rows.append(pd.DataFrame({"variant": "constant_median", "row": np.arange(len(y)), "fold": -1, "participant": pid, "focus": y, "pred": float(np.median(y))}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(cache, index=False, float_format="%.6g")
    return df


def summarise(df: pd.DataFrame, cfg: dict, out: Path) -> pd.DataFrame:
    n = cfg["part_c"]["bootstrap_n"]
    ref = df[df.variant == "spectrum"].reset_index(drop=True)
    rows = []
    for name, g in df.groupby("variant", sort=False):
        g = g.reset_index(drop=True)
        per = (g.pred - g.focus).abs().groupby(g.participant).mean()
        r = {"variant": name, "participants": per.size, "CV_MAE": float((g.pred - g.focus).abs().mean()), "participant_MAE_mean": float(per.mean()),
             "participant_MAE_sd": float(per.std()), "worst_participant_MAE": float(per.max()),
             "Pearson": float(np.corrcoef(g.pred, g.focus)[0, 1]) if g.pred.std() > 0 else np.nan}
        if name not in ("spectrum", "constant_median"):
            m = g.merge(ref[["row", "pred"]], on="row", suffixes=("", "_ref"))
            d = paired_mae_diff(m.focus.to_numpy(), m.pred.to_numpy(), m.pred_ref.to_numpy(), m.participant.to_numpy(), n, cfg["part_c"]["seed"])
            r.update(diff_vs_spectrum=d["diff"], diff_ci_low=d["ci_low"], diff_ci_high=d["ci_high"])
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "cv_summary.csv", index=False, float_format="%.5g")
    return t


def final_c(bundle: Bundle, cfg: dict, out: Path, summary: pd.DataFrame, out_b: Path, log=print) -> dict:
    """Train 3 seeds of the CV winner on the 45 train participants (early stopping on the 10 validation participants), average them, look at test once."""
    cand = summary[~summary.variant.isin(["constant_median"])].sort_values("CV_MAE")
    win = cand.iloc[0].variant
    _, kind, reducer, *_ = L.INFO[win]
    xtr, xva = L.raw_inputs(bundle, "train", cfg, kind), L.raw_inputs(bundle, "val", cfg, kind)
    ytr, yva = bundle.y("train"), bundle.y("val")
    prep = L.LPrep(xtr, ytr, reducer)
    lr = best_lr(out_b, win)
    xte = L.raw_inputs(bundle, "test", cfg, kind, allow_test=True)
    meta = bundle.meta("test").reset_index(drop=True)
    preds = []
    for s in [cfg["seed"], *cfg["extra_seeds"]]:
        net, _, _ = S.fit({"seed": s, "lr": lr}, prep(xtr), ytr, prep(xva), yva, cfg, lambda *_: None)
        preds.append(S.predict(net, prep(xte)))
    p = np.mean(preds, 0)
    y = meta.focus.to_numpy()
    res = {"winner": win, "kind": kind, "lr": lr,
           "single_seed_test_MAE": [float(np.mean(np.abs(q - y))) for q in preds], "seed_averaged": ev3.metrics(y, p)}
    pd.DataFrame({"participant": meta.participant, "window_id": meta.window_id, "focus": y, "pred": p}).to_csv(out / "test_predictions_cv_winner.csv.gz", index=False, float_format="%.6g")
    q = pd.DataFrame({"p": meta.participant, "e": np.abs(p - y)}).groupby("p").e.mean()
    res["test_participant_MAE"] = q.round(2).to_dict()
    (out / "cv_winner_test.json").write_text(json.dumps(res, indent=1, default=float))
    return res
