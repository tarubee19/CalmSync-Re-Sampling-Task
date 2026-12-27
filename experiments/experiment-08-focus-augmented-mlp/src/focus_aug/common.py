"""Shared access to the Experiment 3/4/5/6 code. Nothing here changes windows, labels, split, QC or any definition."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT.parent / "experiment-05-focus-spectrum-features" / "src", ROOT.parent / "experiment-04-focus-eeg-architectures" / "src",
          ROOT.parent / "experiment-06-focus-formula-two-stage" / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
from focus_spec import diagnostics as dg  # noqa: E402,F401
from focus_spec.common import Bundle, d3, ev3, f3  # noqa: E402,F401
from focus_f6 import models as M6, views as V6  # noqa: E402,F401


def load_cfg(path: str | Path | None = None) -> dict:
    path = Path(path or ROOT / "config/experiment.yaml")
    e = yaml.safe_load(path.read_text())
    cfg = yaml.safe_load((path.parent / e["inherit"]).resolve().read_text())
    for k, v in e.items():
        if k == "inherit":
            continue
        assert k not in cfg or k == "seed" and cfg[k] == v, f"this experiment may not redefine inherited key {k!r}"
        cfg[k] = v
    for k in ("exp3", "exp5", "exp6"):
        cfg[f"{k}_results_path"] = str((path.parent / e[f"{k}_results"]).resolve())
    return cfg


def hashes(d: Path) -> dict:
    return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}
