"""Writes results/tables.md (tables only; interpretation is added after the results are in)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def md(df, nd=2):
    return df.round(nd).to_markdown(index=False)


def write(out: Path, cfg: dict) -> Path:
    s = ["# Experiment X tables (generated)\n"]
    if (out / "check_torch_features_vs_numpy_val.csv").exists():
        s += ["**Table 1. The torch feature layer against the earlier numpy features (all validation windows)**\n", md(pd.read_csv(out / "check_torch_features_vs_numpy_val.csv"), 8), ""]
        if (out / "exact_layer_val_mae.csv").exists():
            s += [md(pd.read_csv(out / "exact_layer_val_mae.csv"), 8), ""]
    if (out / "validation_all_runs.csv").exists():
        d = pd.read_csv(out / "validation_all_runs.csv")
        g = d.groupby([c for c in ("variant", "lr") if c in d.columns], dropna=False).agg(seeds=("MAE", "size"), mean_val_MAE=("MAE", "mean"), sd_val_MAE=("MAE", "std"), mean_val_Pearson=("Pearson", "mean")).reset_index()
        if "lr" in g.columns:
            g["lr"] = g["lr"].map(lambda v: "-" if pd.isna(v) else f"{v:g}")
        s += ["**Table 2. Validation MAE at 160 Hz**\n", g.round(2).to_markdown(index=False), ""]
        a = d[d.variant == "A_learnable_bands"]
        if len(a):
            rows = []
            for _, r in a.iterrows():
                e = json.loads(r.edges.replace("'", '"')) if isinstance(r.edges, str) else r.edges
                rows.append({"seed": r.seed, **{f"{k}_Hz": f"{v[0]:.1f}-{v[1]:.1f}" for k, v in e.items()}})
            rows.append({"seed": "formula", "theta_Hz": "4-8", "alpha_Hz": "8-13", "beta_Hz": "13-30"})
            s += ["**Table 3. Band edges found by the learnable filter bank (started at 3-9, 7-14, 12-28 Hz) against the formula's bands**\n", md(pd.DataFrame(rows)), ""]
    if (out / "test_160hz_metrics.csv").exists():
        s += ["**Table 4. Test MAE at 160 Hz (9 participants, evaluated once)**\n", md(pd.read_csv(out / "test_160hz_metrics.csv")), ""]
    if (out / "crossrate_all.csv").exists():
        c = pd.read_csv(out / "crossrate_all.csv"); te = c[c.split == "test"]
        s += ["**Table 5. Test MAE at other sampling rates (FFT resampling, back to 160 Hz), frozen models**\n", md(te.pivot_table(index="model", columns="rate", values="MAE").reset_index()), ""]
    if (out / "diagnose_error_sources_val.csv").exists():
        d = pd.read_csv(out / "diagnose_error_sources_val.csv")
        base = d[d.what_is_perfect == "nothing"][["model", "all_predicted", "true_baseline_predicted_task", "predicted_baseline_true_task", "all_true"]]
        one = d[d.what_is_perfect != "nothing"].pivot_table(index="what_is_perfect", columns="model", values="MAE_if_perfect", sort=False).reset_index()
        s += ["**Table 6a. Two-stage model, validation MAE with parts replaced by the truth**\n", md(base, 2), "",
              "**Table 6b. Validation MAE if only this one part were perfect (everything else still predicted)**\n", md(one, 2), ""]
    if (out / "diagnose_feature_quality_val.csv").exists():
        s += ["**Table 7. How well each formula feature is predicted by the two-stage model (validation)**\n", md(pd.read_csv(out / "diagnose_feature_quality_val.csv"), 3), ""]
    p = out / "tables.md"; p.write_text("\n".join(s)); return p
