"""Writes results/tables.md: the tables only. The written interpretation is added after the results are in."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def md(df: pd.DataFrame, nd: int = 2) -> str:
    return df.round(nd).to_markdown(index=False)


def write(out: Path, cfg: dict) -> Path:
    s = ["# Experiment 6 tables (generated)\n"]
    sel = pd.read_csv(out / "validation_all_runs.csv") if (out / "validation_all_runs.csv").exists() else None
    import json
    if (out / "selection.json").exists():
        t = pd.DataFrame(json.loads((out / "selection.json").read_text())["variants"])
        s += ["**Table 1. Validation MAE at 160 Hz (3 seeds)**\n", md(t[["variant", "kind", "lr", "mean_val_MAE", "sd_val_MAE", "mean_val_Pearson"]]), ""]
    if (out / "test_160hz_metrics.csv").exists():
        s += ["**Table 2. Test MAE at 160 Hz (9 participants, evaluated once)**\n", md(pd.read_csv(out / "test_160hz_metrics.csv")), ""]
    if (out / "crossrate_all.csv").exists():
        c = pd.read_csv(out / "crossrate_all.csv")
        te = c[c.split == "test"]
        for path in ("native", "to160"):
            p = te[(te.path == path) | (te.rate == 160)]
            w = p.pivot_table(index=["model", "method"], columns="rate", values="MAE").reset_index()
            s += [f"**Table 3{'a' if path == 'native' else 'b'}. Test MAE by rate, path = {path}**\n", md(w), ""]
    if (out / "best_method_by_validation.csv").exists():
        s += ["**Table 4. Resampling method and path chosen on validation, with their test MAE**\n", md(pd.read_csv(out / "best_method_by_validation.csv")), ""]
    if (out / "attribution_by_feature.csv").exists():
        a = pd.read_csv(out / "attribution_by_feature.csv")
        a = a[a.method == cfg["f6"]["methods"][0]].pivot_table(index="feature_changed", columns="rate", values="MAE_vs_label").reset_index()
        s += ["**Table 5. Focus change caused by one feature at a time (validation, native path, default resampler)**\n", md(a), ""]
    if (out / "sweep_summary.csv").exists():
        w = pd.read_csv(out / "sweep_summary.csv")
        s += ["**Table 6. Lowest sampling rate (Hz) down to which each feature stays within 1% / 5% of its 160 Hz value (validation)**\n", md(w), ""]
    if (out / "sweep_all.csv").exists():
        m = pd.read_csv(out / "sweep_all.csv"); m = m[m.kind == "model"]
        s += ["**Table 7. Frozen models across the fine sweep (validation MAE against the 160 Hz labels)**\n",
              md(m.pivot_table(index=["name", "method", "path"], columns="rate", values="MAE").reset_index()), ""]
    f = out / "tables.md"
    f.write_text("\n".join(s))
    return f
