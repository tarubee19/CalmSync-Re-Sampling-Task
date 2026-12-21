"""Shared access to Experiment 3/4 code and data. Nothing here changes windows, labels, split or QC."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXP4 = ROOT.parent / "experiment-04-focus-eeg-architectures"
for p in (EXP4 / "src",):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from focus_eeg.data import Bundle, d3, ev3, f3  # noqa: E402,F401  (Experiment 4 re-exports Experiment 3 modules)
from focus_eeg.stats import paired_mae_diff  # noqa: E402,F401


def load_cfg(path: str | Path | None = None) -> dict:
    path = Path(path or ROOT / "config/experiment.yaml")
    e = yaml.safe_load(path.read_text())
    cfg = yaml.safe_load((path.parent / e["inherit"]).resolve().read_text())
    for k, v in e.items():
        if k == "inherit":
            continue
        assert k not in cfg or k == "seed" and cfg[k] == v, f"Experiment 5 may not redefine inherited key {k!r}"
        cfg[k] = v
    cfg["exp3_results_path"] = str((path.parent / e["exp3_results"]).resolve())
    cfg["exp4_results_path"] = str((path.parent / e["exp4_results"]).resolve())
    return cfg


def hashes(d: Path) -> dict:
    import hashlib
    return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}
