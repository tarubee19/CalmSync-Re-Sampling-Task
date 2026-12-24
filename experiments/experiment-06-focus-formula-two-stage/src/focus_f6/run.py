"""``python -m focus_f6.run prepare|train|select|final|crossrate|report|all``  (test windows are read only by final and crossrate)."""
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

from . import diagnose, report, sweep, train as T, xrate
from .common import Bundle, ROOT, hashes, load_cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "select", "final", "crossrate", "sweep", "diagnose", "report", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out, raw = Path(a.results), Path(a.raw)
    out.mkdir(parents=True, exist_ok=True)
    exp3, exp5 = Path(cfg["exp3_results_path"]), Path(cfg["exp5_results_path"])
    before = {"exp3": hashes(exp3), "exp5": hashes(exp5) if exp5.exists() else {}}
    bundle = Bundle(exp3, a.work, cfg)
    cache: dict = {}
    todo = ["prepare", "train", "select", "final", "crossrate", "sweep", "report"] if a.step == "all" else [a.step]
    for step in todo:
        print(f"=== {step} ===", flush=True)
        if step == "prepare":
            if not (out / "data_checks.json").exists():
                from focus_eeg.run import prepare
                prepare(bundle, cfg, raw, out)
        elif step == "train":
            T.train_all(bundle, cfg, out, cache)
        elif step == "select":
            r = T.select(T.collect(out), cfg, out)
            print(pd.DataFrame(r["variants"])[["variant", "kind", "lr", "mean_val_MAE", "sd_val_MAE"]].round(3).to_string(index=False), flush=True)
        elif step == "final":
            if not (out / "test_160hz_metrics.csv").exists():          # the test set is evaluated once at 160 Hz; never re-run
                print(xrate.final160(bundle, cfg, out, json.loads((out / "selection.json").read_text())).round(3).to_string(index=False), flush=True)
        elif step == "crossrate":
            sel = json.loads((out / "selection.json").read_text())
            t = pd.read_csv(out / "crossrate_all.csv") if (out / "crossrate_all.csv").exists() else xrate.crossrate(bundle, cfg, out, sel, print)
            print(xrate.best_methods(t, out).round(3).to_string(index=False), flush=True)
        elif step == "sweep":
            if not (out / "sweep_summary.csv").exists():
                print(sweep.run(bundle, cfg, out, print).round(2).to_string(index=False), flush=True)
        elif step == "diagnose":
            print(diagnose.run(bundle, cfg, out).round(2).to_string(index=False), flush=True)
            print(pd.read_csv(out / "diagnose_feature_quality_val.csv").round(3).to_string(index=False), flush=True)
        elif step == "report":
            print(report.write(out, cfg), flush=True)
    (out / "environment.json").write_text(json.dumps({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                                      "pandas": pd.__version__, "torch": torch.__version__}, indent=1))
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False))
    assert hashes(exp3) == before["exp3"], "an Experiment 3 result file changed"
    assert not before["exp5"] or hashes(exp5) == before["exp5"], "an Experiment 5 result file changed"
    print("Experiment 3 and 5 result files unchanged", flush=True)


if __name__ == "__main__":
    main()
