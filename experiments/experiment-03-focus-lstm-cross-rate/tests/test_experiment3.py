import copy
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focus_lstm import data, evaluate, focus, model as M, run  # noqa: E402

CFG = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())


def noise(seconds=20, seed=0, fs=160):
    return np.random.default_rng(seed).normal(0, 20, (2, seconds * fs))


def test_focus_formula_matches_hand_calculation():
    med, mad = np.zeros(8), np.ones(8)
    f = 1.4826 * np.array([1, 1, 1, 1, 1, 1, 1, 1.0])   # z = +1 everywhere
    lda = 0.436 - 0.367 + 0.206 + 0.206 - 0.513 - 0.013 + 0.173 + 0.153
    assert focus.focus_score(f, med, mad) == pytest.approx(100 / (1 + math.exp(-lda)))
    assert focus.focus_score(med, med, mad) == pytest.approx(50.0)


@pytest.mark.parametrize("name,sign", [("EI", 1), ("TBR", -1), ("MWI", 1), ("alpha", 1), ("beta", -1),
                                       ("theta", -1), ("spectral_entropy", 1), ("wavelet_entropy", 1)])
def test_net_direction_of_every_feature(name, sign):
    f = np.zeros(8); f[focus.NAMES.index(name)] = 1
    assert np.sign(focus.focus_score(f, np.zeros(8), np.ones(8)) - 50) == sign


def test_robust_z_clip_and_zero_mad():
    z = focus.robust_z([100, -100, 7, 2.4826], [0, 0, 3, 1], [1, 1, 0, 1])
    assert np.allclose(z, [5, -5, 0, 1.4826 / 1.4826])
    med, mad = focus.baseline_stats(np.array([[1.0], [2.0], [100.0]]))
    assert med[0] == 2 and mad[0] == 1


def test_bands_and_features():
    assert CFG["bands_hz"] == {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30],
                               "low_beta": [13, 20], "high_beta": [20, 30], "gamma": [30, 45]}
    t = np.arange(640) / 160
    w = np.stack([10 * np.sin(2 * np.pi * 10 * t)] * 2) + np.random.default_rng(0).normal(0, 0.01, (2, 640))
    f = dict(zip(focus.NAMES, data.features8(w, CFG)))
    assert f["alpha"] == pytest.approx(50, rel=0.02)
    assert f["EI"] == pytest.approx(f["beta"] / (f["alpha"] + f["theta"]))
    assert f["TBR"] == pytest.approx(f["theta"] / f["beta"])
    assert 0 <= f["spectral_entropy"] <= 1 and 0 <= f["wavelet_entropy"] <= 1
    assert np.isnan(data.features8(np.zeros((2, 640)), CFG)).all()


def test_window_lengths_pairs_and_single_label():
    out = data.process_signal(noise(), CFG)
    n = len(out["starts"])
    for fs, samples in zip((160, 100, 80, 320), (640, 400, 320, 1280)):
        assert out["windows"][fs].shape == (n, 2, samples)
    assert out["features"].shape == (n, 8)                     # one label source per window, at 160 Hz
    only = data.process_signal(noise(), CFG, rates=[160])
    assert np.array_equal(out["features"], only["features"])   # other rates never influence the labels
    assert np.allclose(np.diff(out["starts"]), 2.0)


def test_paired_windows_cover_the_same_time():
    t = np.arange(20 * 160) / 160
    x = np.stack([30 * np.sin(2 * np.pi * 6 * t + 0.3)] * 2)
    out = data.process_signal(x, CFG)
    ref = out["windows"][160][2]
    for fs in (100, 80, 320):
        back = signal.resample(out["windows"][fs][2], 640, axis=-1)
        assert np.abs(back - ref)[:, 40:-40].max() < 1.0


@pytest.mark.parametrize("fs,tone", [(100, 65.0), (80, 55.0)])
def test_downsampling_is_anti_aliased(fs, tone):
    t = np.arange(1600) / 160
    x = np.stack([np.sin(2 * np.pi * tone * t)] * 2)
    assert np.abs(data.to_rate(x, fs, CFG))[:, 100:-100].max() < 0.01


def test_upsampling_counts_and_reference_unchanged():
    x = noise(10)
    before = x.copy()
    assert data.to_rate(x, 320, CFG).shape == (2, 3200)
    assert np.array_equal(x, before) and np.array_equal(data.to_rate(x, 160, CFG), x)


def test_participant_split_has_no_leakage():
    pids = [f"S{i:03d}" for i in range(1, 107)]
    s = data.split_participants(pids, CFG)
    assert set(s) == set(pids) and s == data.split_participants(pids[::-1], CFG)
    counts = pd.Series(s).value_counts()
    assert counts["train"] == 74 and counts["val"] == 16 and counts["test"] == 16


def test_model_accepts_every_length():
    net = M.FocusLSTM(**CFG["model"])
    for n in (640, 400, 320, 1280):
        y = net(torch.zeros(3, n, 2))
        assert y.shape == (3,) and ((y >= 0) & (y <= 100)).all()


def test_training_and_evaluation_are_reproducible():
    cfg = copy.deepcopy(CFG); cfg["train"].update(max_epochs=2, batch=8)
    cfg["model"] = {"hidden": 8, "layers": 1, "dropout": 0.0, "head": 4}
    x = np.random.default_rng(0).normal(size=(24, 2, 40)).astype(np.float32)
    y = np.linspace(20, 80, 24).astype(np.float32)
    mean, std = M.fit_scaler(x)
    xt = M.prepare(x, mean, std)
    a = M.train(xt, y, xt, y, cfg, "cpu", log=lambda *_: None)
    b = M.train(xt, y, xt, y, cfg, "cpu", log=lambda *_: None)
    assert a[1] == b[1] and np.array_equal(M.predict(a[0], xt), M.predict(b[0], xt))


def test_interrupted_training_resumes_to_the_same_result(tmp_path):
    cfg = copy.deepcopy(CFG); cfg["train"].update(batch=8)
    cfg["model"] = {"hidden": 8, "layers": 1, "dropout": 0.2, "head": 4}
    x = M.prepare(np.random.default_rng(0).normal(size=(24, 2, 40)).astype(np.float32), [0, 0], [1, 1])
    y = np.linspace(20, 80, 24).astype(np.float32)
    quiet = lambda *_: None
    cfg["train"]["max_epochs"] = 4
    full = M.train(x, y, x, y, cfg, "cpu", log=quiet)
    cfg["train"]["max_epochs"] = 2
    M.train(x, y, x, y, cfg, "cpu", log=quiet, state_path=str(tmp_path / "s.pt"))
    cfg["train"]["max_epochs"] = 4
    resumed = M.train(x, y, x, y, cfg, "cpu", log=quiet, state_path=str(tmp_path / "s.pt"))
    assert full[1] == resumed[1] and np.array_equal(M.predict(full[0], x), M.predict(resumed[0], x))


def test_metrics_known_values():
    m = evaluate.metrics([1, 2, 3, 4], [2, 3, 4, 5])
    assert m["MAE"] == m["RMSE"] == m["bias"] == 1 and m["Pearson"] == pytest.approx(1) and m["R2"] == pytest.approx(0.2)


def test_invalid_and_missing_windows():
    bad = noise(); bad[0, 5] = np.nan
    with pytest.raises(ValueError):
        data.process_signal(bad, CFG)
    with pytest.raises(ValueError):
        data.process_signal(noise(3), CFG)
    with pytest.raises(ValueError):
        data.process_signal(noise()[:1], CFG)
    out = data.process_signal(np.zeros((2, 20 * 160)), CFG)
    assert all("flat" in f and "invalid_features" in f for f in out["flags"])


def test_full_pipeline_on_synthetic_participants(tmp_path, monkeypatch):
    cfg = copy.deepcopy(CFG)
    cfg["dataset"]["task_runs"] = [3]
    cfg["train"].update(max_epochs=1); cfg["model"] = {"hidden": 8, "layers": 1, "dropout": 0.0, "head": 4}
    cfg["bootstrap"]["n"] = 50
    monkeypatch.setattr(data, "_load", lambda raw, s, r, c: noise(62, seed=100 * s + r))
    work, res = tmp_path / "w", tmp_path / "r"
    work.mkdir(); res.mkdir()
    tables, infos = [], []
    for s in range(1, 9):
        info, t, _ = data.build_participant(s, tmp_path, work, cfg)
        assert info["status"] == "included", info
        tables += t
    lab = pd.concat(tables)
    lab["split"] = lab.participant.map(data.split_participants(sorted(lab.participant.unique()), cfg))
    lab.to_csv(res / "labels.csv.gz", index=False)
    run.do_train(cfg, work, res, "cpu")
    run.do_evaluate(cfg, work, res, "cpu")
    pred = pd.read_csv(res / "predictions_test.csv.gz")
    assert {"pred_160", "pred_100", "pred_80", "pred_320"} <= set(pred) and pred.window_id.is_unique
    assert len(list((res / "figures").glob("*.png"))) == 7
