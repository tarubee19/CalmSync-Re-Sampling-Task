"""``python -m focus_aug.run prepare|check|train|final|report|all``  (the test windows are read only by ``final``, once)."""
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

from . import mlp
from .common import Bundle, ROOT, f3, hashes, load_cfg
from .featlayer import FeatureLayer


def check_layer(bundle, cfg, out: Path) -> pd.DataFrame:
    """The torch feature layer against the numpy features of Experiments 3-6 on all validation windows, and the Focus MAE it gives."""
    d = mlp.get_data(bundle, cfg, "val")
    layer = FeatureLayer(cfg)
    got = layer(torch.from_numpy(d["x"])).numpy(); ref = d["v"].f8
    ok = np.isfinite(ref).all(1)
    rel = np.abs(got[ok] - ref[ok]) / np.maximum(np.abs(ref[ok]), 1e-12)
    t = pd.DataFrame({"feature": f3.NAMES, "max_relative_difference": rel.max(0), "median_relative_difference": np.median(rel, 0)})
    t.to_csv(out / "check_torch_features_vs_numpy_val.csv", index=False, float_format="%.3g")
    fr = {p: layer(torch.from_numpy(w)).numpy() for p, w in d["rest"].items()}
    st = {p: f3.baseline_stats(f[np.isfinite(f).all(1)]) for p, f in fr.items()}
    med = np.stack([st[p][0] for p in d["v"].pid]); mad = np.stack([st[p][1] for p in d["v"].pid])
    mae = float(np.nanmean(np.abs(f3.focus_score(got, med, mad) - d["v"].y)))
    pd.DataFrame([{"windows": int(ok.sum()), "MAE_exact_torch_layer_vs_label": mae}]).to_csv(out / "exact_layer_val_mae.csv", index=False, float_format="%.3g")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "check", "train", "final", "report", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config); out, raw = Path(a.results), Path(a.raw); out.mkdir(parents=True, exist_ok=True)
    prior = {k: Path(cfg[f"{k}_results_path"]) for k in ("exp3", "exp5", "exp6")}
    before = {k: hashes(d) if d.exists() else {} for k, d in prior.items()}
    bundle = Bundle(prior["exp3"], a.work, cfg)
    lg = lambda *m: print(*m, flush=True)
    for step in (["prepare", "check", "train", "final", "report"] if a.step == "all" else [a.step]):
        lg(f"=== {step} ===")
        if step == "prepare":
            if not (out / "data_checks.json").exists():
                from focus_eeg.run import prepare
                prepare(bundle, cfg, raw, out)
        elif step == "check":
            lg(check_layer(bundle, cfg, out).to_string(index=False)); lg(pd.read_csv(out / "exact_layer_val_mae.csv").to_string(index=False))
        elif step == "train":
            lg(mlp.train(bundle, cfg, out, log=lg).to_string(index=False))
        elif step == "final":
            if not (out / "test_160hz_per_seed.csv").exists():                   # the test set is evaluated once; never re-run
                mlp.final(bundle, cfg, out, log=lg)
        elif step == "report":
            lg(mlp.summarize(out))
    (out / "environment.json").write_text(json.dumps({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                                      "pandas": pd.__version__, "torch": torch.__version__}, indent=1))
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False))
    for k, d in prior.items():
        assert not before[k] or hashes(d) == before[k], f"an Experiment {k[-1]} result file changed"
    lg("Experiment 3, 5 and 6 result files unchanged")


if __name__ == "__main__":
    main()
