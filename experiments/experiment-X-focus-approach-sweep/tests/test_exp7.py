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


def test_round2_runs(tmp_path):
    import torch
    from focus_x import round2
    cfg, b, _ = make_world(tmp_path)
    cfg = copy.deepcopy(cfg)
    for k in ("spectrum", "bands_hz", "total_hz", "wavelet", "downsample"):
        cfg[k] = CFG0[k]
    cfg["fx2"] = {**CFG0["fx2"], "windows_per_participant": 4, "steps": 6, "batch": 16, "eval_every": 3,
                  "variants": [{"name": "welch_bands", "kind": "welch_bands"}, {"name": "mlp_log", "kind": "mlp_log"}, {"name": "mlp_loglin_w", "kind": "mlp_loglin", "weighted": True},
                               {"name": "shallow", "kind": "shallow"}]}
    out = tmp_path / "o"; out.mkdir()
    df = round2.run(b, cfg, out, log=lambda *_: None)
    assert set(df.name) == {"welch_bands", "mlp_log", "mlp_loglin_w", "shallow"} and df.val_MAE.notna().all()
    assert df[df.name == "welch_bands"].bins.iloc[0].keys() >= {"theta", "alpha", "beta"}
    t = round2.final(b, cfg, out, ["welch_bands", "mlp_log"], rates=(100, 80), log=lambda *_: None)
    assert set(t.model) == {"welch_bands", "mlp_log"} and set(t["mode"]) == {"deployed", "hybrid"} and t.MAE.notna().all()
    assert (out / "round2" / "round2_test_160hz.csv").exists()
    from focus_x import round3
    cfg["fx3"] = {"seeds": [0, 1], "variants": [{"name": "m_big", "kind": "mlp_loglin", "hidden": [16, 8], "steps": 6, "weighted": True}]}
    round3.run(b, cfg, out, log=lambda *_: None)
    round2.final(b, cfg, out, round3.names(cfg), rates=(100,), log=lambda *_: None, sub="round3")
    assert "m_big" in round3.summarize(out, cfg)


def test_welch_bands_is_exact_at_the_formula_edges():
    import torch
    from focus_x import round2
    from focus_x.featlayer import FeatureLayer
    from focus_x.common import f3, M6
    cfg = CFG0; layer = FeatureLayer(cfg)
    x = torch.randn(30, 2, 640, dtype=torch.float64) * 12
    ref = layer(x)
    xf = M6.FeatXform(ref.numpy())
    m = round2.WelchBands(layer, xf, init=((3.5, 8.5), (7.5, 13.5), (12.5, 30.5))).double(); m.soft = 0.02
    assert torch.allclose(m.raw(x), ref, rtol=1e-6)               # theta 4-8, alpha 8-13, beta 13-30 (bins inclusive) reproduce the exact features


def test_rates_and_ablation_run(tmp_path):
    from focus_x import ablate, rates, round2, round3
    cfg, b, res = make_world(tmp_path)
    from focus_x.common import f3
    rng = np.random.default_rng(3); pids = sorted(b.man.participant.unique()); st = {"participant": pids}
    for n in f3.NAMES:
        st[f"median_{n}"] = rng.uniform(1, 5, len(pids)); st[f"mad_{n}"] = rng.uniform(0.2, 1, len(pids))
    pd.DataFrame(st).to_csv(res / "baseline_statistics.csv", index=False)
    cfg = copy.deepcopy(cfg)
    for k in ("spectrum", "bands_hz", "total_hz", "wavelet", "downsample", "upsample", "corrected"):
        if k in CFG0:
            cfg[k] = CFG0[k]
    cfg["fx4"] = {"split": "val", "windows_per_participant": 5, "min_windows": 3, "methods": ["exp3_default", "fft"], "rates": [50, 80, 100, 320]}
    out = tmp_path / "o"; out.mkdir()
    fo = rates.run(b, cfg, out, log=lambda *_: None)
    assert {80, 100, 320} <= set(fo.rate) and fo.MAE_vs_160_focus.notna().all()
    assert "theta" not in rates.cut_features(80) and "MWI" in rates.cut_features(80) and rates.cut_features(100) == "none"
    assert "median relative change" in rates.summarize(out)
    cfg["fx2"] = {**CFG0["fx2"], "windows_per_participant": 4, "steps": 6, "batch": 16, "eval_every": 3}
    cfg["fx3"] = {"seeds": [0, 1], "variants": [{"name": "m_big", "kind": "mlp_loglin", "hidden": [16, 8], "steps": 6}]}
    cfg["fx5"] = {"seeds": [0, 1], "compare_to": "m_big", "variants": [{"name": "m_noaug", "kind": "mlp_loglin", "hidden": [16, 8], "steps": 6, "no_aug": True}]}
    round3.run(b, cfg, out, log=lambda *_: None)
    round2.final(b, cfg, out, round3.names(cfg), rates=(100,), log=lambda *_: None, sub="round3")
    ablate.run(b, cfg, out, log=lambda *_: None)
    round2.final(b, cfg, out, ablate.names(cfg), rates=(100,), log=lambda *_: None, sub="ablation")
    assert "test_no_aug" in ablate.summarize(out, cfg)
