"""Data access for Experiment 4. Windows, labels, split and QC are Experiment 3's, rebuilt from its manifest.

Nothing here screens, labels or splits anything: the existing ``labels.csv.gz`` / ``paired_manifest`` decide which windows
exist and which split they belong to. Test windows can only be read with ``allow_test=True``.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXP3 = ROOT.parent / "experiment-03-focus-lstm-cross-rate"
if str(EXP3 / "src") not in sys.path:
    sys.path.append(str(EXP3 / "src"))

from focus_lstm import compact as c3, data as d3, evaluate as ev3, focus as f3, model as m3, run as r3  # noqa: E402,F401


def load_cfg(path: str | Path | None = None) -> dict:
    path = Path(path or ROOT / "config/experiment.yaml")
    e = yaml.safe_load(path.read_text())
    cfg = yaml.safe_load((path.parent / e["inherit"]).resolve().read_text())
    for k, v in e.items():
        if k == "inherit":
            continue
        assert k not in cfg or k == "seed" and cfg[k] == v, f"Experiment 4 may not redefine inherited key {k!r}"
        cfg[k] = v
    cfg["exp3_results_path"] = str((path.parent / e["exp3_results"]).resolve())
    return cfg


class Bundle:
    """Existing windows/labels/split (read-only) plus per-participant resting baselines (R01 clean windows)."""

    def __init__(self, exp3_results: str | Path, work: str | Path, cfg: dict):
        self.cfg, self.work, self.exp3 = cfg, Path(work), Path(exp3_results)
        self.man = r3.tables(self.exp3)                              # usable windows sorted by participant, row
        self.rates = [int(r) for r in cfg["rates"]]

    def pids(self, split: str) -> list[str]:
        return sorted(self.man[self.man.split == split].participant.unique())

    def meta(self, split: str) -> pd.DataFrame:
        return self.man[self.man.split == split].reset_index(drop=True)

    def y(self, split: str) -> np.ndarray:
        return self.man[self.man.split == split].focus.to_numpy(np.float32)

    def windows(self, split: str, fs: int, allow_test: bool = False) -> np.ndarray:
        if split == "test" and not allow_test:
            raise PermissionError("test windows are only read by the final evaluation (allow_test=True)")
        return r3.load_split(self.man, self.work, split, fs)

    def baseline(self, split: str, fs: int, allow_test: bool = False) -> dict[str, np.ndarray]:
        if split == "test" and not allow_test:
            raise PermissionError("test baselines are only read by the final evaluation (allow_test=True)")
        return {p: np.load(self.work / f"{p}_base.npz")[f"x{fs}"] for p in self.pids(split)}


# ---------------------------------------------------------------------------
# Preparation (needs PhysioNet access: run on Colab)
# ---------------------------------------------------------------------------

def fetch_baselines(pids: list[str], raw: Path, cfg: dict) -> None:
    """R01 (eyes-open rest) recordings of the included participants, checksum-verified."""
    from concurrent.futures import ThreadPoolExecutor
    sums = {l.split()[1]: l.split()[0] for l in d3._get(cfg, "SHA256SUMS.txt").decode().splitlines() if len(l.split()) == 2}
    run = cfg["dataset"]["baseline_run"]

    def one(p):
        rel = f"{p}/{p}R{run:02d}.edf"
        dest = raw / rel
        if not (dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sums[rel]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob = d3._get(cfg, rel)
            assert hashlib.sha256(blob).hexdigest() == sums[rel], f"checksum mismatch {rel}"
            dest.write_bytes(blob)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, pids))


def build_baselines(bundle: Bundle, raw: Path) -> pd.DataFrame:
    """Clean R01 windows at every rate, cut and conditioned exactly as in Experiment 3 (same ``process_signal``).
    Each participant's count and feature medians must equal the stored Experiment 3 baseline statistics."""
    cfg = bundle.cfg
    parts = pd.read_csv(bundle.exp3 / "participants.csv").set_index("participant")
    stats = pd.read_csv(bundle.exp3 / "baseline_statistics.csv").set_index("participant")
    rows = []
    for pid in sorted(bundle.man.participant.unique()):
        x = d3._load(raw, int(pid[1:]), cfg["dataset"]["baseline_run"], cfg)
        out = d3.process_signal(x, cfg)
        good = np.array([f == "" for f in out["flags"]])
        med, _ = f3.baseline_stats(out["features"][good])
        ref = stats.loc[pid, [f"median_{n}" for n in f3.NAMES]].to_numpy(float)
        keep = bundle.man[bundle.man.participant == pid].split.iloc[0] == "test"
        rates = bundle.rates if keep else [cfg["dataset"]["native_fs"]]
        np.savez(bundle.work / f"{pid}_base.npz", **{f"x{fs}": out["windows"][fs][good] for fs in rates})
        rows.append({"participant": pid, "clean_windows": int(good.sum()),
                     "expected_windows": int(parts.loc[pid, "baseline_windows"]),
                     "max_rel_median_diff": float(np.max(np.abs(med - ref) / (np.abs(ref) + 1e-9)))})
    df = pd.DataFrame(rows)
    assert (df.clean_windows == df.expected_windows).all(), "baseline window counts differ from Experiment 3"
    assert df.max_rel_median_diff.max() < 1e-3, "baseline feature medians differ from Experiment 3"
    return df


def feature_fidelity(bundle: Bundle, n: int = 150, seed: int = 0) -> dict:
    """Rebuilt 160 Hz windows must reproduce the eight stored features of Experiment 3 (data check only, no model)."""
    cols = [f"f_{k}" for k in f3.NAMES]
    out = {}
    for split in ("train", "val", "test"):
        x, m = bundle.windows(split, 160, allow_test=True), bundle.meta(split)
        idx = np.random.default_rng(seed).choice(len(m), min(n, len(m)), replace=False)
        got = np.stack([d3.features8(x[i].astype(float), bundle.cfg) for i in idx])
        ref = m.loc[idx, cols].to_numpy(float)
        out[split] = float(np.max(np.abs(got - ref) / (np.abs(ref) + 1e-9)))
        assert out[split] < 2e-3, f"{split}: rebuilt windows do not reproduce stored features ({out[split]:.2e})"
    return out
