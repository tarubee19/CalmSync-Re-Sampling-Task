import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from focus_x.common import dg, load_cfg
from focus_x.featlayer import FeatureLayer


def test_matches_numpy_features():
    cfg = load_cfg()
    rng = np.random.default_rng(0)
    t = np.arange(640) / 160
    x = np.stack([[sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for a, f in ((20, 6), (15, 10), (8, 22), (3, 38)))
                   + rng.normal(0, 6, 640) for _ in range(2)] for _ in range(20)])
    ref = np.stack([dg.features_at(w, 160, cfg) for w in x])
    got = FeatureLayer(cfg)(torch.tensor(x)).numpy()
    rel = np.abs(got - ref) / np.abs(ref)
    assert rel.max() < 1e-6, rel.max(0)


def test_differentiable():
    cfg = load_cfg(); x = torch.randn(3, 2, 640, dtype=torch.float64, requires_grad=True) * 10
    FeatureLayer(cfg)(x).sum().backward()
