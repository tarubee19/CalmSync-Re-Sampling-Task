"""results/part_c_cv/report.md, written from the saved files."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .cv import CV_VARIANTS, WHY
from .report import md


def write(out: Path, cfg: dict) -> Path:
    c = cfg["part_c"]
    s = pd.read_csv(out / "cv_summary.csv")
    w = json.loads((out / "cv_winner_test.json").read_text())
    df = pd.read_csv(out / "cv_predictions.csv.gz")
    L, a = [], None
    a = L.append
    a("# Experiment 5, Part C: is the Part B lead real? (cross-validation over participants, 160 Hz only)\n")
    a("## 1. Why this step\n")
    a("In Part B one variant (band powers + entropies) looked much better on the 9 test participants but not on the 10 validation participants. "
      "With so few people, one or two unusual participants can decide a comparison. So here the 55 train + validation participants are split into "
      f"{c['folds']} groups **by participant**. Each group is predicted by a model that never saw those people. Every variant therefore gets an error for all 55 participants, "
      "and the 9 test participants play no part in any decision. Calibration is the same as before (the participant's own resting recording), except in the `_cal` variants, "
      "which use only the first few resting windows to mimic a short calibration on the band.\n")
    a("## 2. Cross-validated results\n")
    a("`CV_MAE` is the mean absolute error over all out-of-fold windows. `participant_MAE_mean` averages per person first, so every person counts the same. "
      "`diff_vs_spectrum` is MAE(variant) minus MAE(spectrum), with a 95 % interval from resampling participants (negative = better than spectrum; an interval that excludes 0 is a reliable difference).\n")
    t = s.copy(); t["why we tried it"] = t.variant.map(WHY).fillna("Always guess the training median (floor for comparison)")
    cols = ["variant", "participants", "CV_MAE", "participant_MAE_mean", "participant_MAE_sd", "worst_participant_MAE", "Pearson", "diff_vs_spectrum", "diff_ci_low", "diff_ci_high", "why we tried it"]
    a(md(t[[x for x in cols if x in t]].sort_values("CV_MAE"), "{:.2f}"))
    best = s[s.variant != "constant_median"].sort_values("CV_MAE").iloc[0]
    a(f"\nLowest cross-validated MAE: **{best.variant}** ({best.CV_MAE:.2f}).\n")
    a("\n## 3. Does a short calibration hurt?\n")
    cal = s[s.variant.str.contains("bands_entropy|bands_ext")][["variant", "CV_MAE", "participant_MAE_mean"]]
    a(md(cal, "{:.2f}"))
    a("\nCompare each variant with its `_cal15` / `_cal8` version: the difference is the price of a shorter resting recording (15 windows is about 32 s, 8 windows about 18 s).\n")
    a("## 4. The CV winner on the test participants (seed-averaged, looked at once)\n")
    a(f"Winner: **{w['winner']}** (learning rate {w['lr']:g}). Three seeds were trained on the 45 training participants (early stopping on the 10 validation participants), their predictions averaged, "
      "and the 9 test participants evaluated. This is a second look at the test set (Part B already looked once), so treat it as descriptive.\n")
    m = w["seed_averaged"]
    a(md(pd.DataFrame([{"model": "seed-averaged " + w["winner"], "MAE": m["MAE"], "RMSE": m["RMSE"], "Pearson": m["Pearson"], "R2": m["R2"]},
                       *[{"model": f"single seed {i + 1}", "MAE": v} for i, v in enumerate(w["single_seed_test_MAE"])]]), "{:.3f}"))
    a("\nPer test participant MAE: " + ", ".join(f"{k} {v}" for k, v in w["test_participant_MAE"].items()) + "\n")
    a("## 5. How to read this\n")
    a("- A variant is only convincingly better than `spectrum` if its `diff_vs_spectrum` interval stays below 0.\n"
      "- Look at `worst_participant_MAE` and `participant_MAE_sd`. A variant that is better on average but fails badly for one person is less trustworthy.\n"
      "- If the Part B lead (`bands_entropy`) is not clearly better here, its good test number was probably the luck of which 9 people were in the test set.\n")
    a("## 6. Limitations\n")
    a("- Focus is formula-derived, so low error does not prove the model measures real attention. Calibration uses the same kind of resting recording that defines the labels.\n"
      "- Cross-validation uses one fixed fold assignment and one seed per fold. Differences of a few tenths are within noise.\n"
      "- The learning rate for each variant was taken from Part B (chosen on validation), not re-tuned per fold.\n"
      "- The short-calibration variants use the first k resting windows only for the reference. The Focus labels still use the whole resting recording.\n"
      "- PhysioNet 160 Hz data is a stand-in for the CalmSync band.\n")
    p = out / "report.md"
    p.write_text("\n".join(L))
    return p
