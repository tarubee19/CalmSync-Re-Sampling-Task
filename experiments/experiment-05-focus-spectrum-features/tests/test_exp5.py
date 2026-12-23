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
from focus_spec import diagnostics as dg, report, spectral as S  # noqa: E402
from focus_spec.common import Bundle, f3, load_cfg  # noqa: E402
from test_exp4 import make_world  # noqa: E402  (synthetic stand-in for the Experiment 3 results and window cache)

CFG0 = load_cfg()


def sine_window(fs, f0=10.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(4 * fs)) / fs
    return (np.sin(2 * np.pi * f0 * t)[None] * np.array([[20.0], [10.0]]) + rng.normal(0, 2, (2, len(t)))).astype(np.float32)


def test_config_inherits_and_does_not_redefine():
    assert CFG0["rates"] == [160, 100, 80, 320] and CFG0["split"] == {"train": 0.70, "val": 0.15}
    assert CFG0["spec"]["fmax_hz"] < 40                    # below the Nyquist of the lowest tested rate (80 Hz)


@pytest.mark.parametrize("method", ["exp3_default", "polyphase_kaiser", "fft", "sharp_polyphase"])
def test_resamplers_give_right_length_and_keep_a_10hz_tone(method):
    x = sine_window(160)[None][0]
    for fs, n in ((100, 400), (80, 320), (320, 1280)):
        y = dg.resample_window(x, fs, method, CFG0)
        assert y.shape == (2, n)
        assert 0.85 < y[0][40:-40].std() / x[0][40:-40].std() < 1.15


def test_log_spectrum_is_in_hz_and_nearly_rate_independent():
    sp = CFG0["spec"]
    x = sine_window(160)
    ref = S.log_spectrum(x[None], 160, sp["fmin_hz"], sp["fmax_hz"])[0]
    assert ref.shape == (2, sp["fmax_hz"] - sp["fmin_hz"] + 1)
    assert ref[0].argmax() == 10 - sp["fmin_hz"]                              # the 10 Hz bin
    for fs in (100, 80, 320):
        y = dg.resample_window(x, fs, "exp3_default", CFG0)
        got = S.log_spectrum(y[None], fs, sp["fmin_hz"], sp["fmax_hz"])[0]
        assert got.shape == ref.shape and np.median(np.abs(got - ref)) < 0.15     # log10 units


def test_prep_fits_on_training_only_and_round_trips():
    rng = np.random.default_rng(0)
    tr, other = rng.normal(5, 2, (200, 20)), rng.normal(50, 9, (50, 20))
    p = S.Prep(tr, 6)
    assert p(tr).shape == (200, 6) and abs(p(tr).mean()) < 0.5
    q = S.Prep.from_state(json.loads(json.dumps(p.state())))
    assert np.allclose(p(other), q(other), atol=1e-4)
    assert S.Prep(tr, None)(other).shape == (50, 20)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    cfg, b, res = make_world(tmp_path_factory.mktemp("w5"))
    rng = np.random.default_rng(3)
    pids = sorted(b.man.participant.unique())
    st = {"participant": pids}
    for n in f3.NAMES:
        st[f"median_{n}"] = rng.uniform(1, 5, len(pids)); st[f"mad_{n}"] = rng.uniform(0.2, 1, len(pids))
    pd.DataFrame(st).to_csv(res / "baseline_statistics.csv", index=False)
    cfg = copy.deepcopy(cfg)
    cfg.update(spec={**CFG0["spec"], "lr_grid": [0.001], "variants": ["spectrum", "pca6"]},
               diagnostics={**CFG0["diagnostics"], "windows_per_participant": 6, "methods": ["exp3_default", "fft"]},
               exp4_results_path=str(res.parent / "exp4"))
    return cfg, b, res


def test_diagnostics_outputs_are_complete(world, tmp_path):
    cfg, b, _ = world
    r = dg.run(b, cfg, tmp_path)
    fc, fo = pd.read_csv(tmp_path / "feature_change_by_rate.csv"), pd.read_csv(tmp_path / "focus_change_from_resampling.csv")
    assert set(fc.feature) == set(f3.NAMES) and set(fc.rate) == {100, 80, 320} and set(fc.method) == {"exp3_default", "fft"}
    assert len(fo) == 6 and (fo.MAE_vs_160_focus >= 0).all() and r["windows"] > 0


def test_pipeline_end_to_end_test_set_unused_until_final(world, tmp_path):
    cfg, b, res = world
    cfg["train"] = {**cfg["train"], "max_epochs": 3, "patience": 3, "batch": 32}
    out = tmp_path / "o"; out.mkdir()
    for f in b.work.glob("S007*"):
        f.rename(f.with_suffix(".hidden"))
    for f in b.work.glob("S008*"):
        f.rename(f.with_suffix(".hidden"))
    df = S.train_all(b, cfg, out, {}, log=lambda *_: None)                 # training/selection cannot touch the test windows
    sel = S.select(df, cfg, out)
    for f in list(b.work.glob("*.hidden")):
        f.rename(f.with_suffix(".npz"))
    assert {c["variant"] for c in sel["candidates"]} == {"spectrum", "pca6"} and sel["selected"]["inputs"] in (6, 120)
    with pytest.raises(PermissionError):
        S.calibrated(b, "test", 160, cfg)
    (out / "final").mkdir()
    allm = S.final(b, cfg, out, sel)
    assert set(allm[allm.model == "Spectrum spectrum"].rate.astype(str)) == {"160", "100", "80", "320", "median"}
    p = pd.read_csv(out / "final" / "spectrum" / "predictions_test.csv.gz")
    net, prep, ck = S.load_checkpoint(out / "runs" / [c for c in sel["candidates"] if c["variant"] == "spectrum"][0]["primary_id"] / "checkpoint.pt", cfg)
    again = S.predict(net, prep(S.calibrated(b, "test", 160, cfg, allow_test=True)))
    assert len(p) == 48 and np.allclose(again, p.pred_160, atol=1e-4)
    # report: fake Experiment 4 folder built from these predictions
    e4 = Path(cfg["exp4_results_path"]) / "final_b2"
    for a in ["LSTM1", "ShallowFBCSPNet", "EEGNet", "LSTM2"]:
        (e4 / a).mkdir(parents=True, exist_ok=True)
        p.to_csv(e4 / a / "predictions_test.csv.gz", index=False)
    allm.assign(model=lambda d: "B2 " + d.model.str.replace("Spectrum ", "")).to_csv(e4 / "all_models_test_metrics.csv", index=False)
    pd.DataFrame().to_csv(out / "x.csv")
    d = tmp_path / "diag"; d.mkdir()
    dg.run(b, cfg, out)
    (out / "data_checks.json").write_text(json.dumps({"feature_fidelity": {"train": 0.0}}))
    vs = S.vs_experiment4(cfg, out)
    assert len(vs) == 16 and np.allclose(vs["diff"], 0)
    text = report.write(out, cfg).read_text()
    assert "Limitations" in text and "Spectrum" in text and "Paired participant-bootstrap" in text


def test_part_b_ladder_runs_end_to_end_and_gates_test(world, tmp_path):
    from focus_spec import ladder as L, ladder_report as LR
    cfg, b, res = world
    cfg = copy.deepcopy(cfg)
    cfg["train"] = {**cfg["train"], "max_epochs": 3, "patience": 3, "batch": 32}
    cfg["part_b"] = {"results_dir": "part_b_160hz"}
    out = tmp_path / "pb"; out.mkdir()
    with pytest.raises(PermissionError):
        L.feats(b, "test", cfg)
    df = L.train_all(b, cfg, out, {}, log=lambda *_: None)
    assert set(df.variant) == {v[0] for v in L.VARIANTS}
    sel = L.select(df, cfg, out)
    assert sel["selected"]["group"] in ("feature", "reduce")          # upper bound and ablations are never selected
    # input widths: reducers shrink, ablations remove inputs, formula8 has 8
    w = {r["variant"]: r["inputs"] for r in sel["variants"]}
    assert w["spectrum"] == 120 and w["formula8_upper_bound"] == 8 and w["spectrum+pca12"] == 12 and w["spectrum+pls8"] == 8
    assert w["spectrum+sel20"] == 20 and w["bands"] == 16 and w["bands_entropy"] == 20 and w["abl_fp1_only"] == 60 and w["abl_below_20hz"] < 120
    t = L.final(b, cfg, out, sel)
    assert "constant_median" in set(t.variant) and not any(v.startswith("abl_") for v in t.variant)
    # formula8 reproduces the formula's z-scores: labels are exactly sigmoid(LDA(z)) only with the formula's own baseline, so check the shape and finiteness here
    z = L.raw_inputs(b, "val", cfg, "formula8")
    assert z.shape[1] == 8 and np.isfinite(z).all() and np.abs(z).max() <= 5 + 1e-6
    # checkpoint round trip
    v = sel["variants"][0]
    ck = __import__("torch").load(out / "runs" / v["primary_id"] / "checkpoint.pt", weights_only=False)
    prep = L.LPrep.from_state(ck["prep"])
    assert prep(L.raw_inputs(b, "val", cfg, v["kind"])).shape[1] == ck["n_in"]
    e4 = tmp_path / "e4" / "final_b2"; e4.mkdir(parents=True)
    pd.DataFrame({"model": ["B2 LSTM1"], "rate": ["160"], "MAE": [12.0], "RMSE": [15.0], "Pearson": [0.8]}).to_csv(e4 / "all_models_test_metrics.csv", index=False)
    text = LR.write(out, cfg, tmp_path / "e4").read_text()
    assert "upper bound" in text and "Per-participant" in text and "Limitations" in text


def test_formula_check_runs(world, tmp_path):
    from focus_spec import ladder as L
    cfg, b, _ = world
    r = L.formula_check(b, copy.deepcopy(cfg), tmp_path)
    assert np.isfinite(r["MAE_formula_vs_label"])


def test_part_c_cv_runs_and_never_loads_test(world, tmp_path):
    from focus_spec import cv, cv_report, ladder as L
    cfg, b, res = world
    cfg = copy.deepcopy(cfg)
    cfg["train"] = {**cfg["train"], "max_epochs": 2, "patience": 2, "batch": 32}
    cfg["part_c"] = {"results_dir": "c", "folds": 3, "inner_val_fraction": 0.3, "seed": 1, "bootstrap_n": 50}
    cfg["part_b"] = {"results_dir": "b"}
    cv.CV_VARIANTS[:] = [v for v in cv.CV_VARIANTS if v[0] in ("spectrum", "bands_entropy", "bands_ext", "bands_entropy_cal15", "spectrum+pls16")]
    for f in b.work.glob("S007*"): f.rename(f.with_suffix(".hidden"))
    for f in b.work.glob("S008*"): f.rename(f.with_suffix(".hidden"))
    out, ob = tmp_path / "c", tmp_path / "b"; out.mkdir(); ob.mkdir()
    df = cv.run_cv(b, cfg, out, ob, lambda *_: None)
    assert set(df.participant) == {f"S{i:03d}" for i in range(1, 7)}               # train + val only, test participants absent
    assert df.groupby("variant").participant.nunique().eq(6).all()
    s = cv.summarise(df, cfg, out)
    assert {"diff_vs_spectrum", "diff_ci_low"} <= set(s.columns) and (s.CV_MAE > 0).all()
    for f in list(b.work.glob("*.hidden")): f.rename(f.with_suffix(".npz"))
    w = cv.final_c(b, cfg, out, s, ob)
    assert w["winner"] in set(s.variant) and len(w["single_seed_test_MAE"]) == 1 + len(cfg["extra_seeds"])
    assert L.raw_inputs(b, "val", cfg, "bands_ext").shape[1] == 2 * (10 + len(L.EXTRA))
    k8 = L.raw_inputs(b, "val", cfg, "bands_entropy@3"); kall = L.raw_inputs(b, "val", cfg, "bands_entropy")
    assert k8.shape == kall.shape and not np.allclose(k8, kall)
    assert "Part C" in cv_report.write(out, cfg).read_text()


def test_robust_z_calibration_variants(world):
    from focus_spec import ladder as L
    cfg, b, _ = world
    cfg = copy.deepcopy(cfg)
    for kind, n in (("bands_entropy_rz", 20), ("bands_ext_rz", 2 * (10 + len(L.EXTRA))), ("spectrum_rz", 120), ("bands_ext_rz@4", 2 * (10 + len(L.EXTRA)))):
        x = L.raw_inputs(b, "val", cfg, kind)
        assert x.shape[1] == n and np.isfinite(x).all(), kind
    x = L.raw_inputs(b, "val", cfg, "bands_entropy_rz"); assert np.abs(x[:, :10]).max() <= 5 + 1e-6      # clipped z block
