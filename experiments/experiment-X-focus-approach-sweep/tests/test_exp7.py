import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "experiment-04-focus-eeg-architectures/tests"))
from focus_x import pipeline as P, train as XT  # noqa: E402
from focus_x.common import load_cfg  # noqa: E402
from test_exp4 import make_world  # noqa: E402

CFG0 = load_cfg()


def test_pipeline_runs_end_to_end(tmp_path):
    cfg, b, _ = make_world(tmp_path)
    cfg = copy.deepcopy(cfg)
    cfg["downsample"] = CFG0["downsample"]
    cfg["fx"] = {**CFG0["fx"], "lr_grid": [0.003], "train": {"max_epochs": 2, "patience": 2, "batch": 64}, "windows_per_participant": 5}
    for k in ("spectrum", "bands_hz", "total_hz", "wavelet"):
        cfg[k] = CFG0[k]
    out = tmp_path / "o"; out.mkdir()
    c = P.check_layer(b, cfg, out)
    assert c.max_relative_difference.max() < 1e-4
    df = P.train_all(b, cfg, out, log=lambda *_: None)
    assert set(df.variant) >= {"A_learnable_bands", "D_restdiff_spec39"} and df.MAE.notna().all()
    t = P.final160(b, cfg, out, df)
    assert t.MAE.notna().all() and {"exact_formula_no_model", "D_restdiff (mean of 3 seeds)"} <= set(t.model)
    x = P.crossrate(b, cfg, out, df, log=lambda *_: None)
    assert set(x.rate) == {160, 100, 80, 320} and x.MAE.notna().all()
