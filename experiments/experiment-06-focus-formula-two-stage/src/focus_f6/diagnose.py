"""Where does the two-stage model's Focus error come from?  Validation participants only (no test data).

For the selected two-stage models the eight features are predicted from the EEG spectrum; the formula then gives Focus.
We replace pieces by their true values and re-score, so the drop in MAE says how much each piece contributes:
  * all predicted                   : the real model
  * true baseline, predicted task   : error that remains if the person's baseline (median/MAD of resting features) were perfect
  * predicted baseline, true task   : error that comes from estimating the baseline alone
  * feature j perfect (z of j true) : error that remains if only feature j were predicted perfectly
  * all true                        : must be ~0 (the label is this formula)
Also per-feature quality of the predicted z-score (correlation, MAE in z units).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M, train as T
from .common import Bundle, f3
from .views import full160


def run(bundle: Bundle, cfg, out: Path) -> pd.DataFrame:
    sel = json.loads((out / "selection.json").read_text())
    v = full160(bundle, "val", cfg, T.fmaxes(cfg))
    y = v.y.astype(float)
    z_true = v.z8()
    med_t, mad_t = v.stats()
    rows, feat = [], []
    for rec in sel["variants"]:
        name = rec["variant"]
        if rec["kind"] != "eeg_two_stage" or "joint" in name:
            continue
        net, prep, _ = T.load_net(out / "runs" / rec["primary_id"] / "checkpoint.pt", cfg)
        key = T.KEYS[name][0]
        fp = M.predict_feats(net, prep, v.sp[key])
        rest = {p: M.predict_feats(net, prep, x) for p, x in v.rest_sp[key].items()}
        st = {p: f3.baseline_stats(r) for p, r in rest.items()}
        med_p = np.stack([st[p][0] for p in v.pid]); mad_p = np.stack([st[p][1] for p in v.pid])
        z_pred = f3.robust_z(fp, med_p, mad_p)
        mae = lambda z: float(np.mean(np.abs(M.focus_from_z(z) - y)))
        base = {"model": name, "all_predicted": mae(z_pred),
                "true_baseline_predicted_task": mae(f3.robust_z(fp, med_t, mad_t)),
                "predicted_baseline_true_task": mae(f3.robust_z(v.f8, med_p, mad_p)),
                "all_true": mae(z_true)}
        rows.append({**base, "what_is_perfect": "nothing"})
        for j, n in enumerate(f3.NAMES):
            zm = z_pred.copy(); zm[:, j] = z_true[:, j]
            rows.append({"model": name, "all_predicted": base["all_predicted"], "what_is_perfect": n, "MAE_if_perfect": mae(zm)})
            feat.append({"model": name, "feature": n, "z_correlation": float(np.corrcoef(z_true[:, j], z_pred[:, j])[0, 1]),
                         "z_MAE": float(np.mean(np.abs(z_true[:, j] - z_pred[:, j]))),
                         "raw_correlation": float(np.corrcoef(v.f8[:, j], fp[:, j])[0, 1]),
                         "weight_x_z_sd": float(abs(f3.WEIGHTS[n][0]) * z_true[:, j].std())})
        # all features perfect except baseline estimated: covered above; per-person offset left in the error
        err = M.focus_from_z(z_pred) - y
        q = pd.DataFrame({"p": v.pid, "e": err}).groupby("p").e.agg(["mean", lambda s: np.mean(np.abs(s - s.mean()))])
        rows.append({"model": name, "all_predicted": base["all_predicted"], "what_is_perfect": "per-person average error removed",
                     "MAE_if_perfect": float(np.mean(np.abs(err - q["mean"].reindex(v.pid).to_numpy())))})
    t = pd.DataFrame(rows); t.to_csv(out / "diagnose_error_sources_val.csv", index=False, float_format="%.4g")
    pd.DataFrame(feat).to_csv(out / "diagnose_feature_quality_val.csv", index=False, float_format="%.4g")
    return t
