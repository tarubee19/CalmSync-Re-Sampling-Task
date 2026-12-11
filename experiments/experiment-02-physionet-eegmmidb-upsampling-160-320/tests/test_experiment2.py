import numpy as np
import pandas as pd
import pytest
from scipy import signal

from conftest import eeg64, synth, write_edf
from upsampling_sr import edf, extract, metrics, preprocess as pp
from calmsync_sr import features as cs


# 1. 160 Hz reference unchanged ------------------------------------------------
def test_reference_not_modified_and_returned_identical(cfg):
    x = synth(40)
    ref = pp.condition(x, 160, cfg)
    before = ref.copy()
    pp.upsample(ref, 160, cfg)
    assert np.array_equal(ref, before)
    df, _ = extract.process_recording(x, cfg, "S001")
    # the 160 Hz rows are exactly the features of the conditioned 160 Hz windows
    w = pp.cut_windows(ref, 160, pp.window_starts_s(40, cfg["windowing"]), 4.0)
    d = pp.detrend_poly(w, 3)
    lc = extract.legacy_cfg(cfg)
    exp = cs.window_features(d[0], 160, "A", lc, extract.feature_status(160, cfg))
    got = df[(df.fs == 160) & (df.window == 0)].iloc[0]
    for k, v in exp.items():
        assert (np.isnan(v) and np.isnan(got[k])) or got[k] == pytest.approx(v, rel=1e-12)


# 2. exactly twice the samples -----------------------------------------------
@pytest.mark.parametrize("n", [3000, 9601, 10000])
def test_twice_samples(cfg, n):
    assert pp.upsample(np.zeros((2, n)), 160, cfg).shape == (2, 2 * n)


def test_upsample_preserves_amplitude_and_removes_images(cfg):
    fs = 160; t = np.arange(fs * 30) / fs
    x = np.vstack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 40 * t)])
    y = pp.upsample(x, fs, cfg)
    mid = slice(1000, -1000)
    assert np.sqrt(np.mean(y[0][mid] ** 2)) == pytest.approx(np.sqrt(0.5), rel=1e-3)
    f, p = signal.welch(y[0][mid], fs=320, nperseg=2048)
    assert p[f >= 80].max() < 1e-6 * p.max()              # no spectral images above the original Nyquist
    # upsampled samples at even indices coincide with the originals (interpolation property)
    assert np.allclose(y[:, ::2][:, 500:-500], x[:, 500:-500], atol=1e-3)


# 3. window boundaries identical in physical time -----------------------------
def test_windows_match_in_time(cfg):
    st = pp.window_starts_s(61.0, cfg["windowing"])
    i0, n0 = pp.window_indices(st, 160, 4.0)
    i1, n1 = pp.window_indices(st, 320, 4.0)
    assert (n0, n1) == (640, 1280)
    assert np.array_equal(i0 / 160, i1 / 320) and np.array_equal(i0 / 160, st)
    assert len(st) == 24 and st[0] == 5.0 and st[-1] + 4 <= 61 - 5


def test_sine_phase_same_in_both_windows(cfg):
    fs = 160; t = np.arange(fs * 40) / fs
    x = np.sin(2 * np.pi * 10 * t)[None]
    y = pp.upsample(x, fs, cfg)
    st = pp.window_starts_s(40, cfg["windowing"])
    a, b = pp.cut_windows(x, 160, st, 4.0), pp.cut_windows(y, 320, st, 4.0)
    assert np.allclose(a[:, 0, ::1], b[:, 0, ::2], atol=1e-3)


# 4. nothing silently lost ------------------------------------------------------
def test_paired_windows_identical_and_manifest_complete(cfg, tmp_path):
    raw = tmp_path / "raw"
    (raw / "S001").mkdir(parents=True); (raw / "S002").mkdir(); (raw / "S003").mkdir(); (raw / "S004").mkdir()
    labs = [f"C{i}." for i in range(62)] + ["Fp1.", "Fp2."]
    write_edf(raw / "S001/S001R02.edf", eeg64(synth(60, seed=1)), labels=labs)
    write_edf(raw / "S002/S002R02.edf", eeg64(synth(60, seed=2)), labels=labs[:-2] + ["Fz..", "Fp2."])   # no Fp1
    write_edf(raw / "S003/S003R02.edf", eeg64(synth(30, seed=3)), labels=labs)                           # too short
    # S004 missing entirely
    out = tmp_path / "w.csv"
    cfg = {**cfg, "dataset": {**cfg["dataset"], "base_url": "file:///nonexistent"}}   # never touch the network
    summ = extract.run_extract(cfg, raw, out, tmp_path / "man", [1, 2, 3, 4], keys={}, log=lambda *_: None)
    man = pd.read_csv(tmp_path / "man/recordings_manifest.csv")
    assert len(man) == 4 and set(man.participant) == {"S001", "S002", "S003", "S004"}
    assert summ["included"] == 1 and summ["excluded"] == 3
    assert (man[man.status == "excluded"].reason.str.len() > 0).all()
    assert "Fp1" in man.loc[man.participant == "S002", "reason"].iloc[0]
    wf = pd.read_csv(out)
    wide = metrics.pair_windows(wf)
    assert len(wf) == 2 * len(wide) == 2 * 24
    assert set(wf.subject) == {"S001"}
    assert set(wf.groupby("fs").n_samples.first()) == {640, 1280}


def test_missing_fp_stops_with_error(tmp_path):
    p = write_edf(tmp_path / "a.edf", synth(10), labels=[f"C{i}." for i in range(64)])
    with pytest.raises(ValueError, match="Fp1"):
        edf.read_channels(p, ["Fp1", "Fp2"])


def test_edf_roundtrip(tmp_path):
    x = synth(10, seed=5)
    labs = [f"C{i}." for i in range(62)] + ["Fp1.", "Fp2."]
    d = np.zeros((64, x.shape[1])); d[62:] = x
    p = write_edf(tmp_path / "a.edf", d, labels=labs)
    y, fs, h, m = edf.read_channels(p, ["Fp1", "Fp2"])
    assert fs == 160 and m == {"Fp1": "Fp1.", "Fp2": "Fp2."} and h.n_signals == 65
    assert np.max(np.abs(y - x)) <= 0.051


# 5. physical frequency axes -----------------------------------------------------
def test_frequency_axes(cfg):
    lc = extract.legacy_cfg(cfg)
    for fs in (160, 320):
        f, _ = cs.welch_psd(np.zeros((2, 4 * fs)) + 1e-9, fs, lc)
        assert f[1] == pytest.approx(1.0) and f[-1] == pytest.approx(fs / 2)
    # a 10 Hz tone lands in alpha at both rates, a 20 Hz tone in the beta-edge, rate-independent
    for fs in (160, 320):
        t = np.arange(4 * fs) / fs
        w = np.vstack([np.sin(2 * np.pi * 10 * t)] * 2)
        f, p = cs.welch_psd(w, fs, lc)
        assert f[np.argmax(p[0])] == pytest.approx(10.0)


def test_all_original_bands_representable_and_status(cfg):
    s0, s1 = extract.feature_status(160, cfg), extract.feature_status(320, cfg)
    assert cfg["bands_hz"]["gamma"] == [30, 45] and cfg["bands_hz"]["beta"] == [13, 30]
    assert all(v in ("ok", "level_mapping_differs") for k, v in s0.items() if k in dict.fromkeys(f for f, *_ in cs.FEATURES))
    assert s0 == {**s1} or {k for k in s0 if s0[k] != s1[k]} == set()
    assert s0["gamma"] == "ok" and s0["beta_c"] == "ok"
    assert s0["rTR_alpha"] == "unavailable_no_post_task_rest"


def test_haar_level_ranges():
    r = {(x["fs"], x["set"]): (x["low_hz"], x["high_hz"]) for x in pp.haar_levels(160) + pp.haar_levels(320)}
    assert r[(160, "D1")] == (40.0, 80.0) and r[(320, "D1")] == (80.0, 160.0)
    assert r[(160, "D4")] == (5.0, 10.0) and r[(320, "D4")] == (10.0, 20.0)
    assert r[(160, "A4")] == (0.0, 5.0) and r[(320, "A4")] == (0.0, 10.0)


def test_hjorth_complexity_is_rate_invariant_for_same_samples():
    x = synth(4)
    assert cs.hjorth_complexity(x)[0] == pytest.approx(cs.hjorth_complexity(x * 7)[0])


# 6. finite outputs or flagged ---------------------------------------------------
def test_outputs_finite_or_flagged(cfg):
    df, info = extract.process_recording(synth(60, seed=9), cfg, "S001")
    comp = [f for f, *_ in cs.FEATURES]
    assert np.isfinite(df[comp].to_numpy(float)).all()
    assert df[cs.SESSION_LEVEL_UNAVAILABLE].isna().all().all()       # unavailable stays NaN, never 0
    assert info["n_samples_320"] == 2 * info["n_samples_160"]


def test_flat_window_is_flagged(cfg):
    w = np.zeros((2, 640))
    assert "flat" in pp.window_flags(w, 160, cfg["window_qc"])
    w = np.random.default_rng(0).standard_normal((2, 640)) * 400
    assert "high_amplitude" in pp.window_flags(w, 160, cfg["window_qc"])


# 7. metrics correct ----------------------------------------------------------------
def test_metrics_known_values(cfg):
    rng = np.random.default_rng(1)
    rows = []
    for s in range(12):
        base = rng.uniform(1, 5)
        for w in range(10):
            a = base * rng.uniform(.8, 1.2)
            rows.append({"subject": f"S{s:03d}", "window": w, "start_s": 5 + 2 * w, "a": a, "b": a * 1.10})
    d = pd.DataFrame(rows)
    wide = d.rename(columns={"a": "alpha_160", "b": "alpha_320"})
    for f, *_ in cs.FEATURES:
        if f != "alpha":
            wide[f + "_160"] = wide.alpha_160 * (1 + hash(f) % 5)
            wide[f + "_320"] = wide.alpha_160 * (1 + hash(f) % 5)
    c2 = {**cfg, "bootstrap": {"n": 20, "ci": .95}}
    rec, win = metrics.feature_metrics(wide, c2)
    r = rec.set_index("feature").loc["alpha"]
    assert r.mean_pct_change == pytest.approx(10.0, abs=1e-8) and r.median_pct_change == pytest.approx(10.0, abs=1e-8)
    assert r.mape_pct == pytest.approx(10.0, abs=1e-8)
    assert r.pearson_rec == pytest.approx(1.0) and r.spearman_rec == pytest.approx(1.0)
    assert r.ba_bias == pytest.approx(np.log(1.1)) and r.ba_loa_low == pytest.approx(np.log(1.1)) and r["class"] == "changed"
    assert win.set_index("feature").loc["alpha", "mae"] == pytest.approx((wide.alpha_320 - wide.alpha_160).abs().mean())
    assert rec.set_index("feature").loc["rTR_alpha", "class"] == "unavailable"


def test_bland_altman_known():
    a = np.array([1., 2, 3, 4, 5]); b = a + np.array([.1, -.1, .1, -.1, .1])
    ba = metrics.bland_altman(a, b, False)
    assert ba["bias"] == pytest.approx(0.02) and ba["loa_high"] - ba["loa_low"] == pytest.approx(2 * 1.96 * ba["sd"])


def test_pair_windows_rejects_mismatch(cfg):
    df, _ = extract.process_recording(synth(40), cfg, "S001")
    with pytest.raises(ValueError):
        metrics.pair_windows(df[~((df.fs == 320) & (df.window == 3))])


# 8. re-run reproducibility -----------------------------------------------------------
def test_rerun_identical(cfg):
    a, _ = extract.process_recording(synth(40, seed=4), cfg, "S001")
    b, _ = extract.process_recording(synth(40, seed=4), cfg, "S001")
    pd.testing.assert_frame_equal(a, b, rtol=1e-10, atol=1e-12)


def test_bootstrap_reproducible(cfg):
    from calmsync_sr import agreement as ag
    rec = pd.DataFrame({"participant": list("ABCDEFGH") * 2, "ref": np.arange(1., 17), "tgt": np.arange(1., 17) * 1.02,
                        "r_win": .99})
    x = ag.bootstrap_criteria(rec, True, True, 50, 7); y = ag.bootstrap_criteria(rec, True, True, 50, 7)
    assert x == y
