"""No-augmentation ablation: the large MLP of round 3, trained on the real training windows only.

Everything else is identical to ``mlp_loglin_big_long`` of round 3 (same network, input, loss, 10000 steps, seeds 0 to 2, validation-only selection).
The only change is that every training batch is drawn from the real training windows without mixing, channel swap, sign flip, time reversal or
amplitude scaling.  Labels are the same exact feature layer, applied to the real windows.  The test participants are evaluated once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from . import round2
from .common import M6
from .featlayer import FeatureLayer
from . import train as XT


def names(cfg):
    return [f"{v['name']}_s{s}" for v in cfg["fx5"]["variants"] for s in cfg["fx5"]["seeds"]]


def run(bundle, cfg, out: Path, log=print) -> pd.DataFrame:
    r2 = out / "round2"; r2.mkdir(exist_ok=True, parents=True)
    layer = FeatureLayer(cfg)
    tr, va = XT.get_data(bundle, cfg, "train"), XT.get_data(bundle, cfg, "val")
    xf = M6.FeatXform(tr["v"].f8[np.isfinite(tr["v"].f8).all(1)])
    rows = []
    for v in cfg["fx5"]["variants"]:
        for seed in cfg["fx5"]["seeds"]:
            kw = {k: x for k, x in v.items() if k not in ("name", "kind", "steps")}
            kw.pop("seed", None)
            m = round2.train_variant(v["kind"], tr, va, cfg, layer, xf, r2, seed=seed, name=v["name"], steps=v.get("steps"), log=log, **kw)
            rows.append({"name": v["name"], "seed": seed, **{k: m[k] for k in ("val_MAE", "val_MAE_hybrid", "best_step", "seconds")}})
            log(f"== {v['name']} seed {seed}: val MAE {m['val_MAE']:.3f} hybrid {m['val_MAE_hybrid']:.3f}")
    df = pd.DataFrame(rows); (out / "ablation").mkdir(exist_ok=True); df.to_csv(out / "ablation" / "ablation_validation.csv", index=False, float_format="%.5g")
    return df


def summarize(out: Path, cfg) -> str:
    """Side by side with the augmented model of round 3 (same network and steps), seed by seed."""
    d = out / "ablation"
    val = pd.read_csv(d / "ablation_validation.csv"); r3 = pd.read_csv(out / "round3" / "round3_validation.csv")
    a = val[val.name == cfg["fx5"]["variants"][0]["name"]].set_index("seed"); b = r3[r3.name == cfg["fx5"]["compare_to"]].set_index("seed")
    t = pd.read_csv(d / "round2_test_160hz.csv"); t["seed"] = t.model.str.extract(r"_s(\d+)$").astype(int)
    t3 = pd.read_csv(out / "round3" / "round2_test_160hz.csv"); t3 = t3[t3.model.str.startswith(cfg["fx5"]["compare_to"] + "_s")]; t3["seed"] = t3.model.str.extract(r"_s(\d+)$").astype(int)
    rows = []
    for s in a.index:
        rows.append({"seed": s,
                     "val_aug": b.loc[s, "val_MAE"], "val_no_aug": a.loc[s, "val_MAE"],
                     "test_aug": t3[(t3.seed == s) & (t3["mode"] == "deployed")].MAE.iloc[0], "test_no_aug": t[(t.seed == s) & (t["mode"] == "deployed")].MAE.iloc[0],
                     "test_hybrid_aug": t3[(t3.seed == s) & (t3["mode"] == "hybrid")].MAE.iloc[0], "test_hybrid_no_aug": t[(t.seed == s) & (t["mode"] == "hybrid")].MAE.iloc[0]})
    r = pd.DataFrame(rows).round(3)
    mean = r.drop(columns="seed").agg(["mean", "std"]).round(3)
    r.to_csv(d / "ablation_per_seed.csv", index=False); mean.to_csv(d / "ablation_summary.csv")
    return r.to_string(index=False) + "\n\nmean and sd over seeds\n" + mean.to_string()
