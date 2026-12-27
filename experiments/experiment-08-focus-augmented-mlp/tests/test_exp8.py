import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "experiment-04-focus-eeg-architectures/tests"))
from focus_aug import mlp  # noqa: E402
from focus_aug.common import dg, load_cfg, M6  # noqa: E402
from focus_aug.featlayer import FeatureLayer  # noqa: E402
from test_exp4 import make_world  # noqa: E402

CFG0 = load_cfg()


def test_torch_layer_matches_numpy_features():
    rng = np.random.default_rng(0); t = np.arange(640) / 160
    x = np.stack([[sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for a, f in ((20, 6), (15, 10), (8, 22), (3, 38))) + rng.normal(0, 6, 640)
                   for _ in range(2)] for _ in range(20)])
    ref = np.stack([dg.features_at(w, 160, CFG0) for w in x])
    got = FeatureLayer(CFG0)(torch.tensor(x)).numpy()
    assert (np.abs(got - ref) / np.abs(ref)).max() < 1e-6


def test_augmentation_only_makes_new_windows():
    pool = torch.randn(40, 2, 640); g = torch.Generator().manual_seed(0)
    x = mlp.augment(pool, 64, g)
    assert x.shape == (64, 2, 640) and torch.isfinite(x).all() and not torch.equal(x, pool[:64])


def test_train_final_report_run(tmp_path):
    cfg, b, _ = make_world(tmp_path)
    cfg = copy.deepcopy(cfg)
    for k in ("spectrum", "bands_hz", "total_hz", "wavelet", "downsample"):
        cfg[k] = CFG0[k]
    cfg["mlp"] = {**CFG0["mlp"], "windows_per_participant": 4, "batch": 16, "eval_every": 3, "seeds": [0, 1],
                  "variants": [{"name": "m_big", "kind": "mlp_loglin", "hidden": [16, 8], "steps": 6},
                               {"name": "m_w", "kind": "mlp_loglin", "hidden": [16, 8], "steps": 6, "weighted": True}]}
    out = tmp_path / "o"; out.mkdir()
    df = mlp.train(b, cfg, out, log=lambda *_: None)
    assert len(df) == 4 and df.val_MAE.notna().all()
    mlp.final(b, cfg, out, rates=(100,), log=lambda *_: None)
    s = mlp.summarize(out)
    assert "m_big" in s and "m_w" in s and (out / "summary.csv").exists()
