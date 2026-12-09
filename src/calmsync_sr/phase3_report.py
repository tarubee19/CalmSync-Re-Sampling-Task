"""Phase 3 run report (generated). Tables are taken from the analysis CSVs of the same run."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .phase1 import package_version, utc_now
from .phase3 import class_matrix, feature_names


def _md(df: pd.DataFrame | None, max_rows: int | None = None, floatfmt: str = ".3g") -> str:
    if df is None or not len(df):
        return "_none_"
    if max_rows and len(df) > max_rows:
        return df.head(max_rows).to_markdown(index=False, floatfmt=floatfmt) + f"\n\n_{len(df) - max_rows} more rows in the CSV._"
    return df.to_markdown(index=False, floatfmt=floatfmt)


def _counts(summ: pd.DataFrame, analysis_set: str) -> pd.DataFrame:
    s = summ[summ.analysis_set == analysis_set]
    c = s.groupby(["track", "fs", "class"]).size().unstack(fill_value=0).reset_index()
    for k in ("stable", "changed", "degraded", "unavailable"):
        if k not in c:
            c[k] = 0
    return c[["track", "fs", "stable", "changed", "degraded", "unavailable"]]


def _matrix_md(summ: pd.DataFrame, analysis_set: str, track: str) -> str:
    m = class_matrix(summ, analysis_set, track)
    if m.empty:
        return "_none_"
    m = m[sorted(m.columns, reverse=True)]
    m.columns = [f"{c} Hz" for c in m.columns]
    return m.reset_index().to_markdown(index=False)


def report_step(run) -> Path:
    d, L = run.data, []
    steps_ok = all(v == "ok" for v in run.steps.values())
    status = "complete" if steps_ok else "incomplete"
    L += [f"# Phase 3 multi-sampling-rate report — run {run.run_id}", "",
          f"- **Run status: {status.upper()}**",
          f"- Origin: {run.origin}; generated {utc_now()}; package {package_version(run.paths)}",
          f"- Run folder: `results/phase3/runs/{run.run_id}/`",
          "- Plan and pre-registered criteria: `docs/phase3_analysis_plan.md`; configs copied into this run folder.",
          "- Resampling a 500 Hz recording is not equivalent to acquiring at a lower rate on a device.", "",
          "## 1. Steps", "", _md(pd.DataFrame([{"step": k, "status": v} for k, v in run.steps.items()])), ""]
    ct = d.get("code_tests")
    if ct:
        L += [f"Code tests (synthetic): {ct['tests']} tests, {ct['failures']} failures, {ct['errors']} errors.", ""]
    dec = d.get("decisions")
    if dec is not None:
        L += ["## 2. Data", "",
              f"- Session 1: {len(dec)} recordings; QC re-run reproduces Phase 2 decisions: "
              f"{run.steps.get('qc') == 'ok'}; excluded from primary: "
              f"{', '.join(dec[dec.decision == 'exclude'].recording)}.", ""]
    win = d.get("windows")
    if win is not None:
        w = win[(win.variant == "primary") & (win.track == "A") & (win.fs == 500)]
        L += [f"- Windows per recording: {sorted(w.groupby('recording').size().unique().tolist())}; "
              f"flagged windows (excluded from primary analysis, same at every rate): {int(w.flagged.sum())} of {len(w)}.", ""]
    rd = d.get("retest_decisions")
    if rd is not None and len(rd):
        L += [f"- Test–retest (sessions 2 and 3): {len(rd)} recordings; decisions "
              f"{rd.decision.value_counts().to_dict()}.", ""]
        ex = rd[rd.decision == "exclude"]
        if len(ex):
            L += [_md(ex[["recording", "reason"]]), ""]
    summ = d.get("analysis", {}).get("summary") if d.get("analysis") else None
    if summ is not None and len(summ):
        L += ["## 3. Classification counts", ""]
        for st in ("primary", "eyes_open"):
            L += [f"**{st}**", "", _md(_counts(summ, st)), ""]
        L += ["## 4. Classification matrices (S/C/D rules in the plan)", ""]
        for st in ("primary", "eyes_open"):
            for tr in ("A", "B"):
                L += [f"### {st}, Track {tr}", "", _matrix_md(summ, st, tr), ""]
        key = run.cfg["phase3"]["key_features"]
        cols = ["track", "fs", "feature", "class", "class_reason", "scale", "rel_change_pct", "bias",
                "loa_low", "loa_high", "pearson", "spearman", "r_win_median", "std_bias", "near_threshold"]
        k = summ[(summ.analysis_set == "primary") & summ.feature.isin(key) & (summ["class"] != "unavailable")]
        k = k[[c for c in cols if c in k]].sort_values(["track", "feature", "fs"], ascending=[True, True, False])
        L += ["## 5. Key features, eyes closed + tasks (recording level; log scale where `scale` = log)", "",
              _md(k, floatfmt=".3g"), "", "Full tables: `analysis/feature_comparison_primary.csv`, "
              "`analysis/feature_comparison_by_condition.csv`, `analysis/participant_summary.csv`.", ""]
    sens = d.get("sensitivity")
    if sens is not None:
        L += ["## 6. Sensitivity analyses: cells whose class changes", "",
              _md(sens[sens.feature == "(summary)"][["sensitivity", "reference", "class_reference", "class_sensitivity"]]), "",
              _md(sens[sens.feature != "(summary)"].drop(columns=["reference"], errors="ignore"), max_rows=80), ""]
    ne = d.get("notch")
    if ne is not None and len(ne):
        n5 = ne[(ne.group == "eyes_closed_and_tasks") & (ne.fs == 500)]
        n5 = n5[["track", "feature", "rel_change_pct", "bias", "pearson"]]
        L += ["## 7. Effect of the CalmSync 50 Hz notch at 500 Hz (with − without)", "", _md(n5, floatfmt=".3g"), ""]
    pk = d.get("peak")
    if pk is not None and len(pk):
        s10 = pk[pk.subject == "sub-10"].round(2)
        oth = pk[pk.subject != "sub-10"]
        L += ["## 8. ~30 Hz peak", "", _md(s10.drop(columns=["subject"])), "",
              f"Other participants: {int(oth.prominent.sum())} of {len(oth)} recording-channels have a peak ≥ "
              f"{run.cfg['phase3']['peak']['prominent_db']} dB; median prominence {oth.prominence_db.median():.2f} dB "
              f"(max {oth.prominence_db.max():.2f}).", ""]
    cmp = d.get("retest_cmp")
    if cmp is not None and len(cmp):
        c = cmp[cmp.ratio_rec.notna()]
        tab = c.groupby(["group", "track", "fs", "vs_retest"]).size().unstack(fill_value=0).reset_index()
        L += ["## 9. Rate-induced change vs test–retest variability (recording level)", "", _md(tab), "",
              "Test–retest variability includes real day-to-day change in state and recording conditions; "
              "it is not a noise floor. Full table: `analysis/retest_comparison.csv`.", ""]
    L += ["## 10. Figures", "", *[f"- `figures/{p.name}`" for p in sorted((run.out / "figures").glob("*.png"))], ""]
    path = run.out / "phase3_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    shutil.copyfile(path, run.base / "phase3_report.md")
    run.write_status(status)
    return path
