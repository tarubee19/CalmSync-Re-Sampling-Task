"""Environment recording, dependency checks and seeds."""

from __future__ import annotations

import json
import platform
import random
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ["mne", "numpy", "scipy", "pandas", "matplotlib", "pyyaml", "requests",
            "pybv", "tabulate", "pytest", "PyWavelets"]
# Packages whose in-memory version can go stale if pip upgrades them after import.
RESTART_SENSITIVE = {"numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
                     "matplotlib": "matplotlib"}
REQUIRED_EXACT = {"mne": "1.13.2"}


def set_seeds(seed: int) -> None:
    """Phase 1 has no randomness; seeds are set so later phases inherit them."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def restart_required() -> list[str]:
    """Packages already imported in this Python process whose installed version
    now differs from the loaded one. Non-empty means: restart the runtime."""
    stale = []
    for dist, module in RESTART_SENSITIVE.items():
        mod = sys.modules.get(module)
        if mod is None:
            continue
        try:
            installed = metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
        loaded = getattr(mod, "__version__", None)
        if loaded and loaded != installed:
            stale.append(f"{dist}: loaded {loaded}, installed {installed}")
    return stale


def check_required_versions() -> list[str]:
    problems = []
    for dist, want in REQUIRED_EXACT.items():
        try:
            have = metadata.version(dist)
        except metadata.PackageNotFoundError:
            have = None
        if have != want:
            problems.append(f"{dist}: need {want}, found {have}")
    return problems


def record_environment(out_path: Path, seed: int, extra: dict | None = None) -> dict:
    info = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "in_colab": "google.colab" in sys.modules,
        "random_seed": seed,
        "packages": package_versions(),
    }
    if extra:
        info.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info
