"""Command line: ``python -m upsampling_sr.run extract|analyze|all``."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import extract, figures, metrics, report_tables

ROOT = Path(__file__).resolve().parents[2]


def analyze(cfg: dict, root: Path) -> None:
    csv = root / "results" / "csv"
    wf = pd.read_csv(csv / "window_features_long.csv")
    wide = metrics.pair_windows(wf, cfg["rates"]["reference_hz"], cfg["rates"]["upsampled_hz"])
    wide.to_csv(csv / "window_features_paired.csv", index=False, float_format="%.10g")
    rec, win = metrics.feature_metrics(wide, cfg)
    rec.to_csv(csv / "feature_metrics_recording_level.csv", index=False, float_format="%.8g")
    win.to_csv(csv / "feature_metrics_window_level.csv", index=False, float_format="%.8g")
    rows = []
    for s, g in wide.groupby("subject"):
        r = {"subject": s, "n_windows": len(g)}
        for f in cfg["key_features"]:
            r[f"{f}_160"], r[f"{f}_320"] = g[f"{f}_160"].mean(), g[f"{f}_320"].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(csv / "recording_means_key_features.csv", index=False, float_format="%.10g")
    metrics.participant_variation(wide, [f for f, *_ in __import__("calmsync_sr.features", fromlist=["x"]).FEATURES],
                                  set(cfg["relative_change_features"])).to_csv(csv / "participant_variation.csv", index=False)
    report_tables.haar_mapping().to_csv(csv / "haar_level_mapping.csv", index=False)
    report_tables.status_table(cfg).to_csv(csv / "feature_status_by_rate.csv", index=False)
    report_tables.filter_response(cfg).iloc[::8].to_csv(csv / "anti_imaging_filter_response.csv", index=False, float_format="%.6g")
    # Sensitivity: unflagged windows only (flags from the 160 Hz window), recordings need enough unflagged windows.
    ok = wide[wide.qc_flags.isna() | (wide.qc_flags == "")]
    keep = ok.groupby("subject").size()
    keep = keep[keep >= cfg["sensitivity"]["min_unflagged_windows"]].index
    sens = ok[ok.subject.isin(keep)]
    rec_s, win_s = metrics.feature_metrics(sens, cfg)
    rec_s.to_csv(csv / "sensitivity_unflagged_recording_level.csv", index=False, float_format="%.8g")
    win_s.to_csv(csv / "sensitivity_unflagged_window_level.csv", index=False, float_format="%.8g")
    pd.DataFrame({"subject": sorted(wide.subject.unique()),
                  "n_windows": wide.groupby("subject").size().reindex(sorted(wide.subject.unique())).to_numpy(),
                  "n_unflagged": ok.groupby("subject").size().reindex(sorted(wide.subject.unique())).fillna(0).astype(int).to_numpy(),
                  "in_sensitivity": [s in set(keep) for s in sorted(wide.subject.unique())]}
                 ).to_csv(csv / "sensitivity_inclusion.csv", index=False)
    figures.make_all(wide, wf, rec, win, cfg, root / "results" / "figures")
    print(rec[["feature", "class"]].groupby("class").size())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "analyze", "all"])
    ap.add_argument("--config", default=str(ROOT / "config" / "experiment.yaml"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data_raw"))
    ap.add_argument("--n-participants", type=int, default=None, help="pilot: first N participants")
    a = ap.parse_args(argv)
    cfg = extract.load_config(a.config)
    if a.step in ("extract", "all"):
        lo, hi = cfg["dataset"]["participants"]
        subjects = list(range(lo, (lo + a.n_participants - 1 if a.n_participants else hi) + 1))
        print(extract.run_extract(cfg, Path(a.raw_dir), ROOT / "results" / "csv" / "window_features_long.csv",
                                  ROOT / "data_manifest", subjects))
    if a.step in ("analyze", "all"):
        analyze(cfg, ROOT)


if __name__ == "__main__":
    main()
