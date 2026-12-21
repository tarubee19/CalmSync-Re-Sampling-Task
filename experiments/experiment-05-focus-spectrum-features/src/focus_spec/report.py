"""results/report.md. Every number is read from the saved CSV/JSON files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if pd.isna(v) else fmt.format(v)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)) + "\n"


def write(out: Path, cfg: dict) -> Path:
    sp, L = cfg["spec"], []
    a = L.append
    fc = pd.read_csv(out / "feature_change_by_rate.csv")
    fo = pd.read_csv(out / "focus_change_from_resampling.csv")
    sel = json.loads((out / "selection.json").read_text())
    test = pd.read_csv(out / "final" / "all_variants_test_metrics.csv").astype({"rate": str})
    vs = pd.read_csv(out / "final" / "vs_experiment4.csv")
    e4 = pd.read_csv(Path(cfg["exp4_results_path"]) / "final_b2" / "all_models_test_metrics.csv").astype({"rate": str})
    chk = json.loads((out / "data_checks.json").read_text())
    a("# Experiment 5: rate-independent spectrum inputs for calibrated Focus prediction\n")
    a("## 1. Idea and setup\n")
    a("Raw EEG samples change meaning when the sampling rate changes (the same number of samples covers a different time span). "
      f"Here each 4 s window is summarised as a log power spectrum in fixed {sp['fmin_hz']}–{sp['fmax_hz']} Hz bins (1 Hz wide, Welch with 1 s segments), "
      "which is measured in Hz and so should look alike at 160, 100, 80 and 320 Hz. The model also sees the same spectrum minus the "
      "participant's own resting (calibration) spectrum, as in Experiment 4. Data, windows, Focus labels, the 45 / 10 / 9 participant split, "
      "the training recipe and the rates are Experiment 3's, unchanged. Only the model input differs. Models are trained at 160 Hz only and run frozen at the other rates.\n")
    a(f"- Variants: `spectrum` (all {4 * (sp['fmax_hz'] - sp['fmin_hz'] + 1)} numbers), and `pcaK` (top K principal components of the standardised input, fitted on 160 Hz training windows only).\n"
      f"- Data checks: rebuilt windows reproduce Experiment 3's stored features (max relative difference {max(chk['feature_fidelity'].values()):.1e}).\n"
      "- The input is a spectrum of the raw EEG. The eight Focus features and the labels are never inputs, but the spectrum does contain what the formula uses, so the model must still learn the formula from it.\n")
    a("## 2. How much do the Focus features change with the sampling rate? (no model)\n")
    a("Validation windows; each window is resampled from 160 Hz, the eight Focus features are recomputed at the new rate and compared with the 160 Hz values. "
      "Median relative change in percent, resampler = Experiment 3's default:\n")
    d = fc[fc.method == "exp3_default"].pivot(index="feature", columns="rate", values="median_rel_change_pct")[[100, 80, 320]].reset_index()
    d.columns = ["feature"] + [f"{c} Hz" for c in d.columns[1:]]
    a(md(d))
    a("\nThe Focus formula applied to these recomputed features (participant's own 160 Hz baseline) gives the Focus change that resampling alone causes, before any model:\n")
    a(md(fo[fo.method == "exp3_default"][["rate", "windows", "MAE_vs_160_focus", "mean_shift", "p90_abs_change", "pearson_vs_160_focus"]]))
    a("\n## 3. Which resampling method disturbs Focus least?\n")
    a("Focus MAE versus the 160 Hz formula Focus, per resampling method and rate (lower is better):\n")
    p = fo.pivot(index="method", columns="rate", values="MAE_vs_160_focus")[[100, 80, 320]].reset_index()
    p.columns = ["method"] + [f"{c} Hz" for c in p.columns[1:]]
    a(md(p))
    a("\nMethods: `exp3_default` = the anti-aliased filter used in Experiments 3 and 4; `polyphase_kaiser` = scipy default polyphase; `fft` = Fourier resampling; `sharp_polyphase` = long filter with cut-off at 95 % of the lower Nyquist. All are applied to the 4 s window.\n")
    a("\n## 4. Validation (160 Hz; the only basis for selection)\n")
    t = pd.DataFrame(sel["candidates"]); t["lr"] = t["lr"].map("{:g}".format)
    a(md(t[["variant", "lr", "seeds", "inputs", "parameters", "mean_val_MAE", "sd_val_MAE", "mean_val_Pearson", "mean_val_R2"]], "{:.3f}"))
    a(f"\nSelected on validation only: **{sel['selected']['variant']}** (mean validation MAE {sel['selected']['mean_val_MAE']:.2f}).\n")
    a("## 5. Test: frozen 160 Hz models at four sampling rates (9 participants, descriptive)\n")
    ref = e4[e4.model.isin(["B2 LSTM1", "B2 ShallowFBCSPNet", "B2 EEGNet", "B2 LSTM2"])]
    both = pd.concat([test, ref])
    w = both.pivot(index="model", columns="rate", values="MAE")[["160", "100", "80", "320"]]
    w["change at 100/80/320 (mean)"] = w[["100", "80", "320"]].mean(axis=1) - w["160"]
    w = w.reset_index()
    w.columns = ["model"] + [f"MAE {c} Hz" for c in ["160", "100", "80", "320"]] + ["mean change vs 160"]
    a(md(w, "{:.3f}"))
    a("\nRows starting `Spectrum` are this experiment; rows starting `B2` are Experiment 4's calibrated raw-EEG models.\n")
    a("\nPaired participant-bootstrap difference in test MAE (selected spectrum model minus the Experiment 4 model; negative = spectrum better):\n")
    a(md(vs[["vs", "rate", "diff", "ci_low", "ci_high"]], "{:+.2f}"))
    a("\n## 6. Limitations\n")
    a("- Only 9 test participants; intervals are wide and the test set was used once, after selection.\n"
      "- The spectrum contains the information the Focus formula uses, so success here shows rate-robustness of this representation, not independent evidence about focus.\n"
      "- Focus is a formula-derived label from the same kind of resting recording used for calibration.\n"
      "- Training was at 160 Hz only; training with several rates (augmentation) was not tried.\n"
      "- Diagnostic features were recomputed on 4 s windows that were resampled individually; Experiments 3 and 4 resampled whole recordings, so edge effects can differ slightly.\n"
      "- PhysioNet motor-task recordings, not CalmSync hardware; a short calibration was not tested.\n")
    p = out / "report.md"
    p.write_text("\n".join(L))
    return p
