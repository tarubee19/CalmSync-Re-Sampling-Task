"""The data-preparation glue that normally needs PhysioNet, exercised with synthetic recordings and a patched EDF reader."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focus_eeg import data as D  # noqa: E402
from focus_eeg.data import Bundle, d3, f3, load_cfg  # noqa: E402

CFG = load_cfg()


def test_build_baselines_and_feature_fidelity(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    res, work = tmp_path / "exp3", tmp_path / "work"; res.mkdir(); work.mkdir()
    split = {"S001": "train", "S002": "val", "S003": "test"}
    base_sig, lab, parts, stats = {}, [], [], []
    for p, s in split.items():
        xb = rng.normal(0, 20, (2, 60 * 160)); xt = rng.normal(0, 20, (2, 60 * 160))
        base_sig[p] = xb
        base, task = d3.process_signal(xb, CFG), d3.process_signal(xt, CFG)
        good = np.array([f == "" for f in base["flags"]]); ok = np.array([f == "" for f in task["flags"]])
        med, mad = f3.baseline_stats(base["features"][good])
        sc = f3.focus_score(task["features"][ok], med, mad)
        np.savez(work / f"{p}.npz", **{f"x{fs}": task["windows"][fs][ok] for fs in (CFG["rates"] if s == "test" else [160])})
        for i, row in enumerate(np.flatnonzero(ok)):
            lab.append({"participant": p, "recording": f"{p}R03", "window_id": f"{p}R03_{row:03d}", "start_s": task["starts"][row],
                        "focus": sc[i], "row": i, "split": s, **{f"f_{n}": task["features"][row, k] for k, n in enumerate(f3.NAMES)}})
        parts.append({"participant": p, "baseline_windows": int(good.sum())})
        stats.append({"participant": p, **{f"median_{n}": v for n, v in zip(f3.NAMES, med)}})
    pd.DataFrame(lab).to_csv(res / "labels.csv.gz", index=False)
    pd.DataFrame(parts).to_csv(res / "participants.csv", index=False)
    pd.DataFrame(stats).to_csv(res / "baseline_statistics.csv", index=False)
    monkeypatch.setattr(d3, "_load", lambda raw, s, run, cfg: base_sig[f"S{s:03d}"])
    b = Bundle(res, work, CFG)
    df = D.build_baselines(b, tmp_path)
    assert (df.clean_windows == df.expected_windows).all() and df.max_rel_median_diff.max() < 1e-6
    assert np.load(work / "S003_base.npz")["x80"].shape[-1] == 320 and np.load(work / "S001_base.npz").files == ["x160"]
    fid = D.feature_fidelity(b, n=20)
    assert max(fid.values()) < 2e-3
    # a tampered baseline must be caught
    base_sig["S002"] = base_sig["S002"] * 1.5
    with pytest.raises(AssertionError):
        D.build_baselines(b, tmp_path)
