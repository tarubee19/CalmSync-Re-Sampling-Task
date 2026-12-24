"""Round 3: the best learned (non-structured) models, repeated over several seeds so the result is evidence and not one lucky run.

Same training as round 2 (augmented windows, exact labels, validation-only selection).  Every variant in ``fx3.variants`` is trained with
every seed in ``fx3.seeds``; the test participants are evaluated once, at 160 Hz and at other device rates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from . import round2
from .common import M6
from .featlayer import FeatureLayer
from . import train as XT


def run(bundle, cfg, out: Path, log=print) -> pd.DataFrame:
    r2 = out / "round2"; r2.mkdir(exist_ok=True, parents=True)
    layer = FeatureLayer(cfg)
    tr, va = XT.get_data(bundle, cfg, "train"), XT.get_data(bundle, cfg, "val")
    xf = M6.FeatXform(tr["v"].f8[np.isfinite(tr["v"].f8).all(1)])
    rows = []
    for v in cfg["fx3"]["variants"]:
        for seed in cfg["fx3"]["seeds"]:
            kw = {k: x for k, x in v.items() if k not in ("name", "kind", "steps")}
            kw.pop("seed", None)
            m = round2.train_variant(v["kind"], tr, va, cfg, layer, xf, r2, seed=seed, name=v["name"], steps=v.get("steps"), log=log, **kw)
            rows.append({"name": v["name"], "seed": seed, **{k: m[k] for k in ("val_MAE", "val_MAE_hybrid", "best_step", "seconds")}})
            log(f"== {v['name']} seed {seed}: val MAE {m['val_MAE']:.3f} hybrid {m['val_MAE_hybrid']:.3f}")
    df = pd.DataFrame(rows); (out / "round3").mkdir(exist_ok=True); df.to_csv(out / "round3" / "round3_validation.csv", index=False, float_format="%.5g")
    return df


def names(cfg):
    return [f"{v['name']}_s{s}" for v in cfg["fx3"]["variants"] for s in cfg["fx3"]["seeds"]]


def summarize(out: Path, cfg) -> str:
    d = out / "round3"
    val = pd.read_csv(d / "round3_validation.csv")
    t = pd.read_csv(d / "round2_test_160hz.csv"); t["variant"] = t.model.str.replace(r"_s\d+$", "", regex=True)
    c = pd.read_csv(d / "round2_crossrate.csv"); c = c[c.split == "test"]; c["variant"] = c.model.str.replace(r"_s\d+$", "", regex=True)
    a = val.groupby("name").agg(val_mean=("val_MAE", "mean"), val_sd=("val_MAE", "std"), val_hybrid_mean=("val_MAE_hybrid", "mean"), seeds=("seed", "size"))
    b = t[t["mode"] == "deployed"].groupby("variant").MAE.agg(test_mean="mean", test_sd="std", test_min="min", test_max="max")
    h = t[t["mode"] == "hybrid"].groupby("variant").MAE.agg(test_hybrid_mean="mean")
    x = c[c["mode"] == "deployed"].pivot_table(index="variant", columns="rate", values="MAE", aggfunc="mean")
    x.columns = [f"test_{k}Hz" for k in x.columns]
    res = a.join(b).join(h).join(x).round(3)
    res.to_csv(d / "round3_summary.csv"); per = t[t["mode"] == "deployed"][["model", "MAE", "RMSE", "mean_shift"]].round(3)
    per.to_csv(d / "round3_per_seed_test.csv", index=False)
    return res.to_string() + "\n\nper seed (test, 160 Hz)\n" + per.to_string(index=False)
