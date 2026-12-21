"""results/part_b_160hz/report.md. Every number is read from the saved CSV/JSON files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .report import md


def participant_table(out: Path, sel: dict, test_pred: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    rows = {}
    for n in names:
        v = next(r for r in sel["variants"] if r["variant"] == n)
        vp = pd.read_csv(out / "runs" / v["primary_id"] / "val_pred.csv.gz")
        rows[f"{n} (val)"] = (vp.pred - vp.focus).abs().groupby(vp.participant).mean()
        if n in test_pred:
            rows[f"{n} (test)"] = (test_pred[n] - test_pred.focus).abs().groupby(test_pred.participant).mean()
    return pd.DataFrame(rows).T


def write(out: Path, cfg: dict, exp4: Path) -> Path:
    sel = json.loads((out / "selection.json").read_text())
    t = pd.DataFrame(sel["variants"]); t["lr"] = t["lr"].map("{:g}".format)
    test = pd.read_csv(out / "test_160hz_metrics.csv")
    tp = pd.read_csv(out / "predictions_test_160hz.csv.gz")
    ref = t.loc[t.variant == "spectrum", "mean_val_MAE"].iloc[0]
    t["change_vs_spectrum"] = t.mean_val_MAE - ref
    sd = sel["selected"]["variant"]
    L, a = [], None
    a = L.append
    a("# Experiment 5, Part B: which inputs give the lowest Focus error at 160 Hz?\n")
    a("## 1. What and why\n")
    a("Following the mentor's advice, the model is given features instead of raw EEG samples, and several ways of picking or compressing features are tried "
      "(PCA was only an example). Everything here is trained, selected and tested at **160 Hz only**, with the participant's own resting recording as calibration, "
      "on the same 45 / 10 / 9 participant split and Focus labels. Other sampling rates are not used in this part. The goal is a lower 160 Hz MAE and a clearer picture of "
      "which information the Focus score depends on.\n")
    a("Each model is a small network (same recipe as Part A). Selection uses validation MAE averaged over 3 seeds, and only among the groups `feature` and `reduce`.\n")
    a("## 2. Validation results (the only basis for selection)\n")
    why = {r[0]: r[5] for r in __import__("focus_spec.ladder", fromlist=["VARIANTS"]).VARIANTS}
    t["why we tried it"] = t.variant.map(why)
    cols = ["variant", "group", "inputs", "lr", "mean_val_MAE", "sd_val_MAE", "change_vs_spectrum", "mean_val_Pearson", "mean_val_R2", "why we tried it"]
    a(md(t[cols], "{:.3f}"))
    a(f"\nSelected on validation only: **{sd}** (mean validation MAE {sel['selected']['mean_val_MAE']:.2f}). "
      "`formula8_upper_bound` gives the model the formula's own eight inputs. Focus is an exact function of them, so a low error there only shows that the formula can be relearned, not that focus was predicted from EEG. It is never a candidate.\n")
    ab = t[t.group == "ablation"][["variant", "mean_val_MAE", "change_vs_spectrum"]]
    a("\n### What does the 160 Hz error depend on?\n")
    a("Each row removes one piece of the full spectrum input. A larger increase in MAE means that piece mattered more (validation only, so differences below about the seed spread are not meaningful).\n")
    a(md(ab, "{:.3f}"))
    a("\n## 3. Test (160 Hz, 9 participants, one frozen model per variant, descriptive only)\n")
    e4 = pd.read_csv(exp4 / "final_b2" / "all_models_test_metrics.csv").astype({"rate": str})
    e4 = e4[(e4.rate == "160") & e4.model.isin(["B2 LSTM1", "B2 ShallowFBCSPNet", "B2 EEGNet", "B2 LSTM2"])][["model", "MAE", "RMSE", "Pearson"]].rename(columns={"model": "variant"})
    a(md(pd.concat([test[["variant", "MAE", "RMSE", "Pearson", "participant_MAE_mean"]], e4]), "{:.3f}"))
    a("\nThe last four rows are the raw-EEG models of Experiment 4 at 160 Hz, copied from its saved results for comparison.\n")
    a("\n## 4. Per-participant error: why can test differ from validation?\n")
    names = [sd, "spectrum"] if sd != "spectrum" else ["spectrum"]
    pt = participant_table(out, sel, tp, names)
    pt.columns = [str(c) for c in pt.columns]
    pt = pt.reset_index().rename(columns={"index": "model / split"})
    a("Mean absolute error per participant (columns are participant ids):\n")
    a(md(pt, "{:.1f}"))
    a("\nWith only 10 validation and 9 test participants, a few people can move the average a lot. Compare the spread across columns before reading a gap between validation and test as a real effect.\n")
    a("\n## 5. Limitations\n")
    a("- Focus is formula-derived, and the calibration recording is the same kind of recording that defines the labels, so low error does not prove the model measures real attention.\n"
      "- Only 10 validation and 9 test participants. Differences of a point or less are not reliable.\n"
      "- PCA, PLS and correlation selection were each tried at a few sizes, not tuned exhaustively. Selection by correlation uses training labels only.\n"
      "- The `formula8_upper_bound` and ablation rows are diagnostics. Ablations are not evaluated on the test set.\n"
      "- PhysioNet 160 Hz data is a stand-in for the CalmSync band, and a short real calibration was not tested.\n")
    fc = json.loads((out / "formula_check.json").read_text()) if (out / "formula_check.json").exists() else None
    if fc:
        a(f"\nSanity check: the formula applied to the rebuilt features and each participant's resting baseline gives Focus within MAE {fc['MAE_formula_vs_label']:.3f} of the stored validation labels, "
          "so the `formula8_upper_bound` inputs really do determine the label.\n")
    p = out / "report.md"
    p.write_text("\n".join(L))
    return p
