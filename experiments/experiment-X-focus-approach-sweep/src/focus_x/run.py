"""``python -m focus_x.run check|train|final|crossrate|diagnose|report|all``  (test windows are read only by final and crossrate)."""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch
import yaml

from . import pipeline as P, report
from .common import Bundle, ROOT, diag6, hashes, load_cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "check", "train", "final", "crossrate", "diagnose", "report", "round2", "round2_final", "round3", "round3_final", "rates", "ablate", "ablate_final", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config); out, raw = Path(a.results), Path(a.raw); out.mkdir(parents=True, exist_ok=True)
    exp3, exp5, exp6 = Path(cfg["exp3_results_path"]), Path(cfg["exp5_results_path"]), Path(cfg["exp6_results_path"])
    before = {k: hashes(d) if d.exists() else {} for k, d in (("exp3", exp3), ("exp5", exp5), ("exp6", exp6))}
    bundle = Bundle(exp3, a.work, cfg)
    todo = ["prepare", "check", "train", "final", "crossrate", "diagnose", "report"] if a.step == "all" else [a.step]
    for step in todo:
        print(f"=== {step} ===", flush=True)
        if step == "prepare":
            if not (out / "data_checks.json").exists():
                from focus_eeg.run import prepare
                prepare(bundle, cfg, raw, out)
        elif step == "check":
            print(P.check_layer(bundle, cfg, out).to_string(index=False), flush=True)
            print(pd.read_csv(out / "exact_layer_val_mae.csv").to_string(index=False), flush=True)
        elif step == "train":
            df = P.train_all(bundle, cfg, out); print(df.groupby("variant").MAE.agg(["mean", "std", "size"]).round(3).to_string(), flush=True)
        elif step == "final":
            if not (out / "test_160hz_metrics.csv").exists():                 # the test set is evaluated once; never re-run
                print(P.final160(bundle, cfg, out, pd.read_csv(out / "validation_all_runs.csv")).round(3).to_string(index=False), flush=True)
        elif step == "crossrate":
            t = pd.read_csv(out / "crossrate_all.csv") if (out / "crossrate_all.csv").exists() else P.crossrate(bundle, cfg, out, pd.read_csv(out / "validation_all_runs.csv"), log=print)
            print(t[t.split == "test"].pivot_table(index="model", columns="rate", values="MAE").round(3).to_string(), flush=True)
        elif step == "round2":
            from . import round2
            print(round2.run(bundle, cfg, out, log=lambda *m: print(*m, flush=True)).to_string(index=False), flush=True)
        elif step == "round2_final":
            from . import round2
            names = cfg["fx2"].get("final", ["welch_bands", "mlp_loglin"])
            if not (out / "round2" / "round2_test_160hz.csv").exists():             # the test set is evaluated once
                t = round2.final(bundle, cfg, out, names, log=lambda *m: print(*m, flush=True))
            print(pd.read_csv(out / "round2" / "round2_test_160hz.csv").round(3).to_string(index=False), flush=True)
            c = pd.read_csv(out / "round2" / "round2_crossrate.csv"); c = c[c.split == "test"]
            print(c.pivot_table(index=["model", "mode"], columns="rate", values="MAE").round(3).to_string(), flush=True)
        elif step in ("round3", "round3_final"):
            from . import round2, round3
            lg = lambda *m: print(*m, flush=True)
            if step == "round3":
                print(round3.run(bundle, cfg, out, log=lg).to_string(index=False), flush=True)
            else:
                if not (out / "round3" / "round2_test_160hz.csv").exists():          # the test set is evaluated once
                    round2.final(bundle, cfg, out, round3.names(cfg), log=lg, sub="round3")
                print(round3.summarize(out, cfg), flush=True)
        elif step == "rates":
            from . import rates
            lg = lambda *m: print(*m, flush=True)
            if not (out / "rates" / "native_focus_change.csv").exists():
                rates.run(bundle, cfg, out, log=lg)
            print(rates.summarize(out), flush=True)
        elif step in ("ablate", "ablate_final"):
            from . import ablate, round2
            lg = lambda *m: print(*m, flush=True)
            if step == "ablate":
                print(ablate.run(bundle, cfg, out, log=lg).to_string(index=False), flush=True)
            else:
                if not (out / "ablation" / "round2_test_160hz.csv").exists():          # the test set is evaluated once
                    round2.final(bundle, cfg, out, ablate.names(cfg), log=lg, sub="ablation")
                print(ablate.summarize(out, cfg), flush=True)
        elif step == "diagnose":
            from focus_f6.common import load_cfg as load6
            ref = out / "exp6_ref"; ref.mkdir(exist_ok=True)               # work on a copy: Experiment 6 result files stay untouched
            for n in ("selection.json",):
                shutil.copy(exp6 / n, ref / n)
            shutil.copytree(exp6 / "runs", ref / "runs", dirs_exist_ok=True)
            print(diag6.run(bundle, load6(), ref).round(2).to_string(index=False), flush=True)
            for f in ("diagnose_error_sources_val.csv", "diagnose_feature_quality_val.csv"):
                shutil.copy(ref / f, out / f)
            shutil.rmtree(ref)
        elif step == "report":
            print(report.write(out, cfg), flush=True)
    (out / "environment.json").write_text(__import__("json").dumps({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                                                    "pandas": pd.__version__, "torch": torch.__version__}, indent=1))
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False))
    for k, d in (("exp3", exp3), ("exp5", exp5), ("exp6", exp6)):
        assert not before[k] or hashes(d) == before[k], f"an Experiment {k[-1]} result file changed"
    print("Experiment 3, 5 and 6 result files unchanged", flush=True)


if __name__ == "__main__":
    main()
