import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "experiment-04-focus-eeg-architectures/tests"))
from focus_f6 import models as M, report, train as T, xrate  # noqa: E402
from focus_f6.common import Bundle, f3, load_cfg  # noqa: E402
from focus_f6.views import condition, full160, resample_any  # noqa: E402
from test_exp4 import make_world  # noqa: E402

CFG0 = load_cfg()


def tone(fs=160, f0=10.0):
    t = np.arange(int(4 * fs)) / fs
    return (np.sin(2 * np.pi * f0 * t)[None, None] * np.array([[[20.0], [10.0]]])).astype(np.float64)


@pytest.mark.parametrize("method", ["exp3_default", "polyphase_kaiser", "fft", "sharp_polyphase"])
def test_resampler_round_trip_keeps_a_10hz_tone(method):
    x = tone()
    for fs in (100, 80, 320):
        d = resample_any(x, 160, fs, method, CFG0)
        assert d.shape[-1] == 4 * fs and 0.95 < d[0, 0, 40:-40].std() / x[0, 0].std() < 1.05      # gain is preserved up or down
        b = resample_any(d, fs, 160, method, CFG0)
        assert b.shape == x.shape and np.abs(b - x)[..., 60:-60].max() < 0.2


def test_config_inherits_and_formula_tables_agree():
    assert CFG0["rates"] == [160, 100, 80, 320] and CFG0["f6"]["fmax_variants"]["spec39"] < 40
    z = np.random.default_rng(0).normal(size=(5, 8))
    lda = (z * np.array([f3.WEIGHTS[n][0] * f3.WEIGHTS[n][1] for n in f3.NAMES])).sum(1)
    assert np.allclose(M.focus_from_z(z), 100 / (1 + np.exp(-lda)))
    med, mad = np.ones(8), np.full(8, 0.5)
    raw = med + 0.5 * 1.4826 * z
    assert np.allclose(M.focus_from_raw(__import__("torch").tensor(raw), __import__("torch").tensor(np.tile(med, (5, 1))),
                                         __import__("torch").tensor(np.tile(mad, (5, 1)))).numpy(), M.focus_from_z(np.clip(z, -5, 5)), atol=1e-3)


def test_feature_transform_round_trips():
    raw = np.abs(np.random.default_rng(1).normal(2, 3, (100, 8))) * np.array([1, 10, 100, 1, 1, 1, 0.1, 0.01])
    xf = M.FeatXform(raw)
    assert np.allclose(xf.inv(xf.fwd(raw)), raw, rtol=1e-4)
    assert np.allclose(M.FeatXform.from_state(json.loads(json.dumps(xf.state()))).inv(xf.fwd(raw)), raw, rtol=1e-4)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    cfg, b, res = make_world(tmp_path_factory.mktemp("w6"))
    cfg = copy.deepcopy(cfg)
    cfg["train"] = {**cfg["train"], "max_epochs": 3, "patience": 3, "batch": 32}
    cfg["f6"] = {**CFG0["f6"], "lr_grid": [0.001], "lr_grid_formula": [0.01], "formula_train": {"max_epochs": 3, "patience": 3},
                 "methods": ["exp3_default", "fft"], "windows_per_participant": 5}
    cfg["downsample"], cfg["spec"] = CFG0["downsample"], CFG0["spec"]
    return cfg, b


def test_formula_models_recover_the_formula_and_two_stage_runs_end_to_end(world, tmp_path):
    cfg, b = world
    out = tmp_path / "o"; out.mkdir()
    for f in b.work.glob("S007*"):
        f.rename(f.with_suffix(".hidden"))
    for f in b.work.glob("S008*"):
        f.rename(f.with_suffix(".hidden"))
    df = T.train_all(b, cfg, out, {}, log=lambda *_: None)             # training cannot touch the test windows
    sel = T.select(df, cfg, out)
    for f in list(b.work.glob("*.hidden")):
        f.rename(f.with_suffix(".npz"))
    assert set(df.variant) == set(T.ALL) and sel["selected_two_stage"]["kind"] == "eeg_two_stage"
    lin = df[df.variant == "formula_linear"].iloc[0]
    assert len(lin.learned_weights) == 8 and len(lin.true_weights) == 8
    with pytest.raises(PermissionError):
        full160(b, "test", cfg, T.fmaxes(cfg))
    t = xrate.final160(b, cfg, out, sel)
    assert set(t.model) == set(T.ALL) | {"formula_exact_no_model"}
    # (the synthetic labels are not the formula, so only the real data can show MAE ~ 0 here; Part B measured 1.5e-6)
    assert t.MAE.notna().all() and (t.windows > 0).all()
    c = xrate.crossrate(b, cfg, out, sel, log=lambda *_: None)
    assert set(c.rate) == {160, 100, 80, 320} and set(c.path.unique()) == {"-", "native", "to160"}
    r = xrate.best_methods(c, out)
    assert set(r.model) == set(c.model) and r.val_MAE_mean_3_rates.notna().all()
    a = pd.read_csv(out / "attribution_by_feature.csv")
    assert set(a.feature_changed) >= {"none (all at 160 Hz)", "all eight", "wavelet_entropy"}
    none = a[a.feature_changed == "none (all at 160 Hz)"]
    assert none.MAE_vs_label.nunique() == 1                                          # nothing changed: same error at every rate and method
    from focus_f6 import sweep
    cfg["sweep"] = {"rates": [128, 100, 64, 40], "methods": ["exp3_default"], "windows_per_participant": 4, "tolerances_pct": [1, 5]}
    s = sweep.run(b, cfg, out, log=lambda *_: None)
    assert set(s.feature) == set(f3.NAMES) and {"lowest_rate_within_1pct", "lowest_rate_within_5pct"} <= set(s.columns)
    sw = pd.read_csv(out / "sweep_all.csv")
    assert set(sw[sw.kind == "model"].name) >= {"formula_exact_no_model", "formula_linear"}
    assert not ((sw.rate == 40) & (sw.path == "native") & sw.name.str.contains("two_stage")).any()    # spectra above Nyquist are skipped, not faked
    from focus_f6 import diagnose
    d = diagnose.run(b, cfg, out)
    # (all_true is ~0 only on the real data, where the label is the formula; the synthetic labels are not)
    assert set(d.what_is_perfect) >= {"nothing", "wavelet_entropy", "per-person average error removed"}
    text = report.write(out, cfg).read_text()
    assert "Table 3a" in text and "Table 5" in text and "Table 6" in text and "Table 7" in text
