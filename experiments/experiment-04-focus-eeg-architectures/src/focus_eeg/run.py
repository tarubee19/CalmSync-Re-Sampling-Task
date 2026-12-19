"""``python -m focus_eeg.run prepare|b2|select|final|report|all``   (``all`` = the five steps in order)

Order matters and is enforced: no test window is read before ``final`` (selection uses validation results only).
Every step is idempotent, so a lost runtime can simply re-run ``all``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import b2, report_b2
from .data import Bundle, EXP3, ROOT, build_baselines, c3, feature_fidelity, fetch_baselines, load_cfg


def hashes(d: Path) -> dict:
    return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}


def prepare(bundle: Bundle, cfg: dict, raw: Path, out: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True); bundle.work.mkdir(parents=True, exist_ok=True)
    c3.fetch(bundle.man, raw, cfg); print("task recordings ready", flush=True)
    fetch_baselines(sorted(bundle.man.participant.unique()), raw, cfg); print("baseline recordings ready", flush=True)
    c3.rebuild(bundle.man, raw, bundle.work, cfg); print("windows rebuilt", flush=True)
    base = build_baselines(bundle, raw)
    base.to_csv(out / "baseline_window_check.csv", index=False)
    fid = feature_fidelity(bundle)
    (out / "data_checks.json").write_text(json.dumps({"feature_fidelity": fid, "baseline_participants": int(len(base)),
                                                      "baseline_max_rel_median_diff": float(base.max_rel_median_diff.max())}, indent=1))
    print("data checks passed", fid, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "b2", "select", "final", "report", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out, raw = Path(a.results), Path(a.raw)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp3 = Path(cfg["exp3_results_path"])
    before = hashes(exp3)
    bundle = Bundle(exp3, a.work, cfg)
    cache: dict = {}
    todo = ["prepare", "b2", "select", "final", "report"] if a.step == "all" else [a.step]
    for step in todo:
        print(f"=== {step} ===", flush=True)
        if step == "prepare":
            if not (out / "data_checks.json").exists():
                prepare(bundle, cfg, raw, out)
        elif step == "b2":
            b2.b2_runs(bundle, cfg, out, device, cache)
        elif step == "select":
            r = b2.b2_select(b2.collect(out), cfg, out)
            print(pd.DataFrame(r["candidates"])[["arch", "lr", "seeds", "mean_val_MAE", "sd_val_MAE"]].round(3).to_string(index=False))
        elif step == "final":
            (out / "final_b2").mkdir(exist_ok=True)
            b2.b2_final(bundle, cfg, out, json.loads((out / "selection_b2.json").read_text()), device)
        elif step == "report":
            print(report_b2.write(out, cfg, exp3))
    (out / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
        "braindecode": __import__("braindecode").__version__, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}, indent=1))
    (out / "config_resolved.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items()}, sort_keys=False))
    assert hashes(exp3) == before, "an Experiment 3 result file changed"
    print("Experiment 3 result files unchanged:", len(before))


if __name__ == "__main__":
    main()
