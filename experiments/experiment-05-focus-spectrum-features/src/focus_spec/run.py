"""``python -m focus_spec.run prepare|diagnose|train|select|final|report|all``

Order is enforced: test windows are read only by ``final``. Every step is idempotent, so a lost runtime can re-run ``all``.
``prepare`` rebuilds the windows exactly as Experiment 4 does and asserts they reproduce Experiment 3's stored features.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch
import yaml

from . import cv, cv_report, diagnostics, ladder, ladder_report, report, spectral
from .common import Bundle, ROOT, hashes, load_cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "diagnose", "train", "select", "final", "report", "partb", "partc", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out, raw = Path(a.results), Path(a.raw)
    out.mkdir(parents=True, exist_ok=True)
    exp3, exp4 = Path(cfg["exp3_results_path"]), Path(cfg["exp4_results_path"])
    before = {"exp3": hashes(exp3), "exp4": hashes(exp4) if exp4.exists() else {}}
    bundle = Bundle(exp3, a.work, cfg)
    cache: dict = {}
    todo = ["prepare", "diagnose", "train", "select", "final", "report", "partb"] if a.step == "all" else ["prepare", "partc"] if a.step == "partc" else [a.step]
    for step in todo:
        print(f"=== {step} ===", flush=True)
        if step == "prepare":
            if not (out / "data_checks.json").exists():
                from focus_eeg.run import prepare
                prepare(bundle, cfg, raw, out)
        elif step == "diagnose":
            if not (out / "focus_change_from_resampling.csv").exists():
                print(diagnostics.run(bundle, cfg, out), flush=True)
        elif step == "train":
            spectral.train_all(bundle, cfg, out, cache)
        elif step == "select":
            r = spectral.select(spectral.collect(out), cfg, out)
            print(pd.DataFrame(r["candidates"])[["variant", "lr", "seeds", "mean_val_MAE", "sd_val_MAE"]].round(3).to_string(index=False))
        elif step == "final":
            (out / "final").mkdir(exist_ok=True)
            if not (out / "final" / "vs_experiment4.csv").exists():      # test set is evaluated once; never re-run
                spectral.final(bundle, cfg, out, json.loads((out / "selection.json").read_text()))
                spectral.vs_experiment4(cfg, out)
        elif step == "report":
            print(report.write(out, cfg))
        elif step == "partc":
            oc, ob = out / cfg["part_c"]["results_dir"], out / cfg["part_b"]["results_dir"]; oc.mkdir(exist_ok=True)
            df = cv.run_cv(bundle, cfg, oc, ob, print)
            summ = cv.summarise(df, cfg, oc)
            print(summ.round(3).to_string(index=False), flush=True)
            if not (oc / "cv_winner_test.json").exists():
                print(cv.final_c(bundle, cfg, oc, summ, ob), flush=True)
            print(cv_report.write(oc, cfg), flush=True)
        elif step == "partb":
            ob = out / cfg["part_b"]["results_dir"]; ob.mkdir(exist_ok=True)
            print("formula check", ladder.formula_check(bundle, cfg, ob), flush=True)
            df = ladder.train_all(bundle, cfg, ob, cache)
            sel = ladder.select(df, cfg, ob)
            print(pd.DataFrame(sel["variants"])[["variant", "group", "lr", "mean_val_MAE", "sd_val_MAE"]].round(3).to_string(index=False), flush=True)
            if not (ob / "test_160hz_metrics.csv").exists():
                print(ladder.final(bundle, cfg, ob, sel).round(3).to_string(index=False), flush=True)
            print(ladder_report.write(ob, cfg, exp4), flush=True)
    (out / "environment.json").write_text(json.dumps({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                                      "pandas": pd.__version__, "torch": torch.__version__}, indent=1))
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False))
    assert hashes(exp3) == before["exp3"], "an Experiment 3 result file changed"
    assert not before["exp4"] or hashes(exp4) == before["exp4"], "an Experiment 4 result file changed"
    print("Experiment 3 and 4 result files unchanged", flush=True)


if __name__ == "__main__":
    main()
