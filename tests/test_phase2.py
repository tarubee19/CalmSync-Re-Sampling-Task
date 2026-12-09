"""Phase 2 code tests: windows, alignment, anti-aliasing, Nyquist rules, features on
known signals, unavailable features, QC flags, reproducibility and an end-to-end run
on a synthetic dataset. Synthetic data only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calmsync_sr import features, phase1, phase2, preprocessing as pp, qc  # noqa: E402
from calmsync_sr.config import load_all  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "preprocessing.yaml").read_text(encoding="utf-8"))
AA = CFG["resampling"]["anti_alias"]
RATES = [500, 242, 128, 100, 80]
FS0 = 500


def tone(f, seconds=60.0, fs=FS0, amp=10.0, phase=0.0):
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t + phase)


def amplitude_at(x, fs, f):
    """Amplitude of a tone at frequency f via projection on the middle of the signal."""
    n = len(x)
    seg = x[n // 4: 3 * n // 4]
    t = (np.arange(n)[n // 4: 3 * n // 4]) / fs
    c, s = np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)
    return 2 * np.hypot(seg @ c, seg @ s) / len(seg)


# ---------------------------------------------------------------------------
# Windows and alignment
# ---------------------------------------------------------------------------

def test_window_lengths_and_shared_start_times():
    starts = pp.window_starts_s(300.0, CFG["windowing"])
    assert starts[0] == 5.0 and starts[-1] == 291.0 and len(starts) == 144
    assert np.allclose(np.diff(starts), 2.0)
    expected = {500: 2000, 242: 968, 128: 512, 100: 400, 80: 320}
    for fs in RATES:
        idx, n = pp.window_indices(starts, fs, 4.0)
        assert n == expected[fs]
        assert np.allclose(idx / fs, starts)          # same start times in seconds
        w = pp.cut_windows(np.zeros((2, 300 * fs)), fs, starts, 4.0)
        assert w.shape == (144, 2, expected[fs])


def test_window_indices_reject_misaligned_rates():
    with pytest.raises(ValueError):
        pp.window_indices(np.array([5.0, 7.3]), 242, 4.0)  # 7.3 s * 242 Hz is not an integer


@pytest.mark.parametrize("fs", [242, 128, 100, 80])
def test_resampling_preserves_time_alignment(fs):
    # A 7.3 Hz tone with a known phase: after resampling, the samples must lie on the
    # same continuous waveform (no delay), checked away from the edges.
    x = tone(7.3, 30, phase=0.4)
    y = pp.resample(x, FS0, fs, AA)
    assert len(y) == 30 * fs
    t = np.arange(len(y)) / fs
    ref = 10 * np.sin(2 * np.pi * 7.3 * t + 0.4)
    mid = slice(5 * fs, 25 * fs)
    assert np.max(np.abs(y[mid] - ref[mid])) < 0.01  # < 0.1 % of amplitude
    # An impulse at 10 s stays centred at 10 s.
    imp = np.zeros(30 * FS0)
    imp[10 * FS0] = 1.0
    r = pp.resample(imp, FS0, fs, AA)
    assert abs(np.argmax(r) / fs - 10.0) <= 0.5 / fs


# ---------------------------------------------------------------------------
# Anti-aliasing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs,f_in,f_alias", [(80, 45.0, 35.0), (80, 50.0, 30.0), (100, 55.0, 45.0),
                                             (128, 70.0, 58.0), (242, 130.0, 112.0)])
def test_components_above_nyquist_are_removed(fs, f_in, f_alias):
    y = pp.resample(tone(f_in), FS0, fs, AA)
    assert amplitude_at(y, fs, f_alias) < 10 * 10 ** (-55 / 20)   # >= 55 dB down
    naive = tone(f_in)[:: FS0 // fs] if FS0 % fs == 0 else None
    if naive is not None:  # taking every nth sample would alias at full amplitude
        assert amplitude_at(naive, fs, f_alias) > 9.0


@pytest.mark.parametrize("fs,f_pass", [(242, 45.0), (128, 45.0), (100, 40.0), (80, 30.0)])
def test_passband_is_flat(fs, f_pass):
    y = pp.resample(tone(f_pass), FS0, fs, AA)
    assert abs(20 * np.log10(amplitude_at(y, fs, f_pass) / 10)) < 0.1


def test_anti_alias_specs():
    for fs in [242, 128, 100, 80]:
        spec = pp.resample_spec(FS0, fs, AA)
        assert spec.nyquist_hz == fs / 2 and abs(spec.passband_edge_hz - 0.8 * fs / 2) < 1e-9
        assert spec.numtaps % 2 == 1 and spec.up * FS0 == spec.down * fs
    assert pp.resample_spec(FS0, 500, AA) is None


def test_conditioning_filters():
    x = np.vstack([tone(50.0) + tone(10.0), tone(0.1) + tone(10.0)])
    a = pp.condition(x, FS0, CFG, "A")
    assert amplitude_at(a[0], FS0, 50.0) < 0.05               # notch
    assert amplitude_at(a[1], FS0, 0.1) < 0.1                 # high-pass
    assert abs(amplitude_at(a[0], FS0, 10.0) - 10) < 0.05     # alpha untouched
    b = pp.condition(np.vstack([tone(32.5), tone(25.0)]), FS0, CFG, "B")
    assert amplitude_at(b[0], FS0, 32.5) < 0.01               # Track B FIR: >= 60 dB from 32 Hz
    assert abs(amplitude_at(b[1], FS0, 25.0) - 10) < 0.2      # -0.1 dB (45 Hz Butterworth + FIR)


def test_detrend_removes_cubic_exactly():
    t = np.linspace(0, 1, 2000)
    w = (3 + 2 * t - 5 * t ** 2 + 4 * t ** 3)[None, None, :] * np.ones((1, 2, 1))
    assert np.max(np.abs(pp.detrend_poly(w, 3))) < 1e-9


# ---------------------------------------------------------------------------
# Availability (Nyquist rules)
# ---------------------------------------------------------------------------

def test_availability_rules():
    av = phase2.availability_table(CFG).set_index(["track", "fs", "feature"])["status"]
    for fs in (500, 242, 128):
        assert av["A", fs, "gamma"] == "ok" and av["A", fs, "beta_c"] == "ok"
        assert av["A", fs, "rms_avg"] == "ok"
    assert av["A", 100, "gamma"] == "attenuated_near_nyquist"        # 45 Hz > 0.8 x 50 Hz
    assert av["A", 100, "rel_alpha_avg"] == "attenuated_near_nyquist"
    assert av["A", 100, "beta"] == "ok"
    for f in ("gamma", "beta_c", "rel_delta", "rel_theta", "rel_alpha_avg", "MWI", "high_beta_share",
              "spectral_entropy_avg"):
        assert av["A", 80, f] == "unavailable_above_nyquist"           # 45 Hz >= 40 Hz
    assert av["A", 80, "beta"] == "ok" and av["A", 80, "high_beta"] == "ok"   # 30 Hz < 32 Hz
    assert av["A", 80, "kurtosis_avg"] == "bandwidth_reduced"
    assert av["A", 100, "hjorth_complexity_avg"] == "bandwidth_reduced"
    assert all(av["A", fs, "wavelet_entropy_avg"] == "level_mapping_differs" for fs in RATES)
    for fs in RATES:
        assert av["B", fs, "gamma"] == "not_defined_in_track" and av["B", fs, "beta_c"] == "not_defined_in_track"
        assert av["B", fs, "rel_alpha_avg"] == "ok" and av["B", fs, "rms_avg"] == "ok"
        for f in features.SESSION_LEVEL_UNAVAILABLE:
            assert av["A", fs, f] == "unavailable_no_post_task_rest" == av["B", fs, f]


# ---------------------------------------------------------------------------
# Features on known signals
# ---------------------------------------------------------------------------

def feats(w, fs=FS0, track="A"):
    a = features.availability(fs, track, CFG, pp.resample_spec(FS0, fs, AA))
    return features.window_features(w, fs, track, CFG, a.set_index("feature")["status"].to_dict())


def test_band_power_of_known_sine():
    fs = 500
    t = np.arange(4 * fs) / fs
    w = np.vstack([10 * np.sin(2 * np.pi * 10 * t), 20 * np.sin(2 * np.pi * 10 * t)])
    v = feats(w)
    # Power of a sine = A^2 / 2: (50 + 200) / 2 averaged over channels = 125 µV².
    assert abs(v["alpha"] - 125) / 125 < 0.02
    assert v["alpha"] > 100 * max(v["theta"], v["beta"], v["delta"])
    assert abs(v["FAA"] - np.log(4)) < 0.01                      # ln α(Fp2) − ln α(Fp1)
    assert abs(v["rms_avg"] - (10 + 20) / 2 / np.sqrt(2)) < 0.05
    assert abs(v["hjorth_complexity_avg"] - 1) < 0.01            # pure sine
    assert abs(v["kurtosis_avg"] - (-1.5)) < 0.01                # excess kurtosis of a sine
    assert v["coh_alpha"] > 0.99                                 # identical waveform shape


def test_ratios_from_two_tones():
    fs = 500
    t = np.arange(4 * fs) / fs
    x = 6 * np.sin(2 * np.pi * 6 * t) + 3 * np.sin(2 * np.pi * 20 * t)   # θ power 18, β power 4.5
    v = feats(np.vstack([x, x]))
    assert abs(v["TBR"] - 4.0) / 4 < 0.03
    assert abs(v["arousal"] - 0.25) / 0.25 < 0.03
    assert abs(v["theta_c"] - (np.log(v["theta"]) - 0.595 * np.log(v["delta"]))) < 1e-12
    bc = (np.log(v["beta"]) - 0.120 * np.log(v["delta"])
          - 0.713 * (np.log(v["gamma"]) - 0.099 * np.log(v["delta"])))
    assert abs(v["beta_c"] - bc) < 1e-12


def test_relative_powers_sum_to_one_and_entropies():
    rng = np.random.default_rng(0)
    from scipy import signal
    sos = signal.butter(4, [0.5, 45], btype="band", fs=FS0, output="sos")
    noise = signal.sosfiltfilt(sos, rng.normal(size=(2, 4 * FS0)))
    v = feats(noise)
    f, p = features.welch_psd(noise, FS0, CFG)
    tot = features.band_power(f, p, 0.5, 45)
    parts = sum(features.band_power(f, p, *CFG["bands_hz"][b]) for b in ("delta", "theta", "alpha", "beta", "gamma"))
    assert np.allclose(parts, tot)                               # inclusive edges, no double counting
    assert v["spectral_entropy_avg"] > 0.85                      # broadband
    t = np.arange(4 * FS0) / FS0
    assert feats(np.vstack([np.sin(2 * np.pi * 10 * t)] * 2))["spectral_entropy_avg"] < 0.3
    assert 0 <= v["wavelet_entropy_avg"] <= 1
    assert v["coh_alpha"] < 0.9                                  # independent channels


def test_unavailable_features_are_nan():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(2, 4 * 80))
    v = feats(w, fs=80, track="A")
    for f in ("gamma", "beta_c", "rel_alpha_avg", "MWI", "spectral_entropy_avg"):
        assert np.isnan(v[f])
    for f in features.SESSION_LEVEL_UNAVAILABLE:
        assert np.isnan(v[f])
    assert np.isfinite(v["beta"]) and np.isfinite(v["FAA"]) and np.isfinite(v["kurtosis_avg"])
    vb = feats(w, fs=80, track="B")
    assert np.isfinite(vb["rel_alpha_avg"]) and np.isnan(vb["gamma"])


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------

def test_window_flags_and_decisions():
    rng = np.random.default_rng(2)
    w = rng.normal(scale=10, size=(10, 2, 2000))
    w[3, 0, 500:600] += 300           # blink-sized deflection
    w[6, 1] = 0.0                     # flat
    wf = qc.window_flags(w, CFG)
    assert wf.flag_high_amplitude.tolist() == [i == 3 for i in range(10)]
    assert wf.flag_flat.tolist() == [i == 6 for i in range(10)]
    chq = pd.DataFrame({"flat": [False, False]})
    assert qc.recording_decision(chq, wf, CFG)[0] == "retain_with_window_flags"
    assert qc.recording_decision(pd.DataFrame({"flat": [True, False]}), wf, CFG)[0] == "exclude"
    many = wf.assign(flagged=[True] * 6 + [False] * 4)
    assert qc.recording_decision(chq, many, CFG)[0] == "exclude"
    assert qc.recording_decision(chq, wf.assign(flagged=False), CFG)[0] == "retain"


# ---------------------------------------------------------------------------
# Recording-level extraction: pairing, flags, reproducibility
# ---------------------------------------------------------------------------

def synthetic_recording(seconds=30, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * FS0) / FS0
    base = 15 * np.sin(2 * np.pi * 10 * t) + 8 * np.sin(2 * np.pi * 6 * t) + rng.normal(scale=5, size=(2, len(t)))
    return base + 20 * np.sin(2 * np.pi * 50 * t)   # with mains


def test_extract_recording_pairs_windows_and_is_reproducible():
    x = synthetic_recording()
    starts = pp.window_starts_s(30, CFG["windowing"])
    y = pp.condition(x, FS0, CFG, "A")
    wf = qc.window_flags(pp.cut_windows(y, FS0, starts, 4.0), CFG)
    wf.loc[2, "flagged"] = True
    df1 = phase2.extract_recording(x, CFG, wf)
    df2 = phase2.extract_recording(x, CFG, wf)
    pd.testing.assert_frame_equal(df1, df2)                       # bit-identical rerun
    n_win = len(starts)
    assert len(df1) == 2 * len(RATES) * n_win
    for (track, fs), g in df1.groupby(["track", "fs"]):
        assert g.window.tolist() == list(range(n_win))
        assert np.allclose(g.t_start_s, starts)
        assert (g.n_samples == 4 * fs).all()
        assert g.flagged.tolist() == wf.flagged.tolist()          # same flags at every rate
    a500 = df1[(df1.track == "B") & (df1.fs == 500)].alpha.values
    a80 = df1[(df1.track == "B") & (df1.fs == 80)].alpha.values
    assert np.allclose(a500, a80, rtol=0.02)                      # in-band power survives resampling


# ---------------------------------------------------------------------------
# End to end on the synthetic dataset
# ---------------------------------------------------------------------------

def test_phase2_end_to_end(tmp_path):
    from synthetic import SyntheticDataset
    from test_phase1 import make_project
    subjects = ["sub-01"]
    ds = SyntheticDataset(tmp_path, subjects, seconds=30, eyesopen_removed=0)
    paths, cfg = make_project(tmp_path, ds, subjects)
    shutil_copy = __import__("shutil").copy
    shutil_copy(ROOT / "configs" / "preprocessing.yaml", paths.configs / "preprocessing.yaml")
    shutil_copy(ROOT / "configs" / "phase1_flagged_channels.csv", paths.configs / "phase1_flagged_channels.csv")
    phase1.run_pipeline(phase1.start_run(paths, cfg, origin="test"), fetch=ds.fetch)
    cfg_all = load_all(paths)
    cfg_all["preprocessing"] = phase2.load_cfg(paths)
    run = phase2.start_run(paths, cfg_all, origin="test")
    report = phase2.run_pipeline(run, make_figures=True)
    assert run.steps == {"reverify": "ok", "qc": "ok", "smoke": "ok"}
    text = report.read_text()
    assert "COMPLETE" in text and "QC table" in text and "smoke test" in text.lower()
    dec = pd.read_csv(run.out / "qc" / "recording_decisions.csv")
    assert len(dec) == 5 and set(dec.condition_group) == {"eyes_open_possible_ica", "eyes_closed_and_tasks"}
    table = pd.read_csv(run.out / "qc" / "qc_table.csv")
    assert list(table.columns) == ["recording", "condition", "channel", "source", "issue", "decision", "reason"]
    assert (run.out / "qc" / "psd_fp1_fp2_all_recordings.png").exists()
    sm = pd.read_csv(run.out / "smoke_test" / "smoke_checks.csv")
    assert len(sm) == 2 * 2 * len(RATES)
