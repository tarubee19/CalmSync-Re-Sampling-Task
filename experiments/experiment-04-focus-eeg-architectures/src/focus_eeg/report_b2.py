"""results/report.md: the calibrated (B2) comparison only. Numbers are read from saved CSV/JSON files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    def cell(v):
        return fmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("–" if pd.isna(v) else str(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)) + "\n"


def write(out: Path, cfg: dict, exp3: Path) -> Path:
    sel = json.loads((out / "selection_b2.json").read_text())
    allruns = pd.read_csv(out / "validation_all_runs.csv")
    allruns = allruns[allruns.variant == "B2"]
    chk = json.loads((out / "data_checks.json").read_text())
    test = pd.read_csv(out / "final_b2" / "all_models_test_metrics.csv").astype({"rate": str})
    test = test[test.model != "B2 Deep4Net"]   # needs >= 441 samples: cannot run at 100/80 Hz, so it is not part of the cross-rate table
    ref, a, L = sel["reference"], None, []
    a = L.append
    a("# Experiment 4: calibrated (B2) comparison of EEG models for CalmSync Focus\n")
    a("This report covers only the calibrated setting, which matches the product: the band records a short calm resting calibration, "
      "and every later 4 s window is scored against it. "
      "All numbers are generated from the CSV/JSON files in this folder.\n")
    a("## 1. Setup\n")
    a("- Data, preprocessing, QC, windows (4 s, 2 s step, 640 samples at 160 Hz), formula-derived Focus labels and the participant-wise split "
      "(45 train / 10 validation / 9 test) are Experiment 3's and unchanged. Inputs are raw Fp1/Fp2 only; the eight Focus features are never inputs.\n"
      f"- Calibration: for each participant the clean eyes-open resting recording (R01; median 18, range 10 to 27 clean windows) is processed with the "
      f"same pipeline. During training {cfg['paired']['k_baseline']} random resting windows per participant are embedded and averaged each step; "
      "at evaluation all clean resting windows are used. No labels or features are used from the calibration.\n"
      "- B2 model: one shared trunk (the published network, or an Experiment 3 LSTM body) maps a window to an 8-number embedding. The head sees "
      "[task embedding, task embedding minus mean calibration embedding] and outputs Focus 0 to 100 (100*sigmoid). The same trunk and weights embed the task and calibration windows.\n"
      "- Trunks: EEGNet, ShallowFBCSPNet (Braindecode, length-agnostic final layer), Deep4Net (supplementary 160 Hz benchmark), "
      "LSTM1 (2 layers x 64 units) and LSTM2 (1 layer x 32 units) with the Experiment 3 sizes, as the calibrated LSTM baselines.\n"
      f"- Training recipe is Experiment 3's (Adam, weight decay {cfg['train']['weight_decay']}, Huber delta {cfg['train']['huber_delta']}, batch {cfg['train']['batch']}, "
      f"at most {cfg['train']['max_epochs']} epochs, patience {cfg['train']['patience']}, early stopping on validation MAE). Only the learning rate was tuned, over {cfg['b2']['lr_grid']}. "
      "Three seeds were run at each architecture's best learning rate.\n"
      f"- Data checks: rebuilt windows reproduce the stored features (max relative difference {max(chk['feature_fidelity'].values()):.1e}); resting window counts and medians "
      f"match Experiment 3 for all {chk['baseline_participants']} participants.\n")
    a("## 2. Validation (160 Hz; the only basis for selection)\n")
    t = pd.DataFrame(sel["candidates"]); t["lr"] = t["lr"].map("{:g}".format)
    a(md(t[["arch", "lr", "seeds", "parameters", "mean_val_MAE", "sd_val_MAE", "mean_val_RMSE", "mean_val_Pearson", "mean_val_R2", "cross_rate_eligible"]], "{:.3f}"))
    a("\nMean and standard deviation are over seeds. Per-run values: `validation_all_runs.csv`.\n")
    a(f"\nReference for the improvement rule: {ref['model']} (mean validation MAE {ref['mean_val_MAE']:.2f}), the better calibrated LSTM. "
      f"A model counts as a meaningful improvement only if its mean validation MAE is at least {sel['rule']['min_improvement_mae']} lower, the 95% participant-bootstrap interval "
      "of the paired MAE difference (primary seed) excludes zero in its favour, and Pearson is not lower.\n")
    rows = []
    for arch, c in sel["comparisons"].items():
        d = c["paired_MAE_vs_reference"]
        rows.append({"arch": arch, "MAE_diff_vs_ref": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "meaningful": c["meaningful_improvement"]})
    a(md(pd.DataFrame(rows), "{:+.2f}"))
    s = sel["selected_for_cross_rate"]
    a(f"\n**Selected for the cross-rate experiment** (lowest mean validation MAE among models that can process every rate): "
      f"B2 {s['arch']} (lr {s['lr']:g}, mean validation MAE {s['mean_val_MAE']:.2f}). Selection used validation results only.\n")
    a("## 3. Test: frozen 160 Hz checkpoints at four sampling rates\n")
    a("The primary-seed checkpoint of each architecture (its learning rate chosen on validation) was evaluated once on the 9 test participants at 160, 100, 80 and 320 Hz, "
      "with no retraining or fine-tuning. The calibration windows are taken from the same recording at the evaluated rate. Labels are the 160 Hz labels at every rate. "
      "Test results for all architectures are shown descriptively; the choice above does not depend on them. Deep4Net is left out of this table: it needs at least 441 samples per window, so it cannot run at 100 or 80 Hz (its validation result is in section 2).\n")
    show = test[test.rate.isin(["160", "100", "80", "320"])][["model", "rate", "MAE", "RMSE", "Pearson", "Spearman", "R2", "bias"] +
                                                         [c for c in ["dMAE_vs_160", "mean_abs_pred_change_vs_160", "participant_MAE_mean", "participant_MAE_sd"] if c in test.columns]]
    a(md(show, "{:.3g}"))
    med = test[(test.rate == "median")].iloc[:1]
    if len(med):
        a(f"\nFloor for context: predicting the training median for everyone gives test MAE {med.MAE.iloc[0]:.2f} (RMSE {med.RMSE.iloc[0]:.2f}).\n")
    a("## 4. Limitations\n")
    a("- Focus is a formula-derived proxy relative to a personal resting baseline; it is not validated ground truth, and the calibration recording is the same kind of recording that defines the label.\n"
      "- Nine test participants and one split; ten validation participants, so differences of a few Focus points are within noise (see the paired intervals).\n"
      "- The data are PhysioNet motor and motor-imagery runs (some include real movement); the product is for seated, still wearers. This has not been tested here.\n"
      "- The calibration in this dataset is about a minute of eyes-open rest; the model is not validated for shorter or noisier calibrations.\n"
      "- Only the 160 Hz model was trained; other rates are tested frozen. Kernel sizes are in samples, so their duration changes with rate; 320 Hz is interpolation; 80 Hz cannot represent frequencies above 40 Hz.\n"
      "- Hyper-parameter search is small (three learning rates); validation-based selection is optimistic for every candidate alike.\n")
    p = out / "report.md"
    p.write_text("\n".join(L))
    return p
