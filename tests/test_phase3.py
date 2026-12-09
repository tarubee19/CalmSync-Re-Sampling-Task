"""Phase 3 code tests: agreement metrics, the pre-registered classification, window pairing,
test-retest tables, peak detection, the no-notch variant and an end-to-end synthetic run.
Synthetic data only."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calmsync_sr import agreement, phase1, phase2, phase3, preprocessing as pp  # noqa: E402
from calmsync_sr.config import load_all  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "preprocessing.yaml").read_text(encoding="utf-8"))
P3 = yaml.safe_load((ROOT / "configs" / "phase3.yaml").read_text(encoding="utf-8"))
CRIT = P3["classification"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_paired_metrics_known_values():
    rng = np.random.default_rng(0)
    ref = np.exp(rng.normal(size=50))
    p = agreement.paired(ref, ref * 1.10, log_scale=True, rel_ok=True)
    assert p["rel_change_pct"] == pytest.approx(10.0)
    assert p["bias"] == pytest.approx(np.log(1.1))
    assert p["pearson"] == pytest.approx(1.0) and p["spearman"] == pytest.approx(1.0)
    assert p["loa_low"] == pytest.approx(np.log(1.1)) and p["loa_high"] == pytest.approx(np.log(1.1))
    assert p["ccc"] < 1.0                                    # bias lowers concordance
    q = agreement.paired(ref, ref + 0.5, log_scale=False, rel_ok=False)
    assert q["bias"] == pytest.approx(0.5) and q["mae"] == pytest.approx(0.5)
    assert "rel_change_pct" not in q                         # not defined for this feature
    assert q["std_bias"] == pytest.approx(0.5 / ref.std(ddof=1))
    neg = agreement.paired(np.array([-1.0, 1, 2, 3]), np.array([-1.0, 1, 2, 3]), False, True)
    assert "rel_change_pct" not in neg                       # non-positive values: no ratio


def test_classification_rules():
    c = agreement.classify
    assert c(0.99, 0.99, 0.97, 0.05, 0.01, CRIT) == ("stable", "")
    cls, why = c(0.99, 0.99, 0.97, 0.05, 0.20, CRIT)        # 20 % offset, perfect correlation
    assert cls == "changed" and why == "systematic_bias"
    cls, why = c(0.99, 0.99, 0.97, 0.30, None, CRIT)
    assert cls == "changed" and why == "systematic_bias"
    cls, why = c(0.93, 0.96, 0.95, 0.05, None, CRIT)
    assert cls == "changed" and why == "moderate_precision"
    assert c(0.99, 0.99, 0.70, 0.0, 0.0, CRIT)[0] == "degraded"
    assert c(0.89, 0.99, 0.95, 0.0, 0.0, CRIT)[0] == "degraded"
    assert c(np.nan, 0.99, 0.95, 0.0, 0.0, CRIT)[0] == "degraded"   # missing counts as failing
    assert agreement.near_threshold({"r_rec": (0.93, 0.97), "std_bias": (0.0, 0.1)}, CRIT) == "r_rec"


def test_bootstrap_is_clustered_and_reproducible():
    rng = np.random.default_rng(1)
    rec = pd.DataFrame({"participant": np.repeat([f"p{i}" for i in range(8)], 4),
                        "ref": np.exp(rng.normal(size=32))})
    rec["tgt"] = rec.ref * np.exp(rng.normal(scale=0.05, size=32))
    rec["r_win"] = 0.95
    a = agreement.bootstrap_criteria(rec, True, True, 200, 7)
    b = agreement.bootstrap_criteria(rec, True, True, 200, 7)
    assert a == b
    assert a["r_rec"][0] <= a["r_rec"][1] <= 1.0


# ---------------------------------------------------------------------------
# Window pairing and recording tables
# ---------------------------------------------------------------------------

def fake_windows(n_sub=6, tasks=("eyesclosed", "music", "eyesopen"), n_win=20, seed=0):
    """Window table shaped like extract_step output. Feature behaviour at target rates:
    alpha identical; theta x1.3 at every rate; FAA = independent noise at 80 Hz."""
    rng = np.random.default_rng(seed)
    names = phase3.feature_names()
    rows = []
    for s in range(n_sub):
        sub = f"sub-{s + 1:02d}"
        level = rng.normal()
        for task in tasks:
            rid = f"{sub}_{task}"
            base = {f: np.exp(level + rng.normal(scale=0.3, size=n_win)) for f in names}
            for variant in ("primary", "no_notch"):
                for track in ("A", "B"):
                    for fs in (500, 242, 128, 100, 80):
                        v = {f: base[f].copy() for f in names}
                        if fs != 500:
                            v["theta"] = base["theta"] * 1.3
                            if fs == 80:
                                v["FAA"] = rng.normal(size=n_win)
                        for w in range(n_win):
                            rows.append({"recording": rid, "subject": sub, "session": "ses-session1",
                                         "task": task, "group": phase2.condition_group(task),
                                         "variant": variant, "track": track, "fs": fs, "window": w,
                                         "t_start_s": 5 + 2 * w, "n_samples": 4 * fs,
                                         "flagged": w == 0, "phase2_decision": "retain",
                                         **{f: v[f][w] for f in names}})
    return pd.DataFrame(rows)


def test_recording_table_within_r_and_flags():
    win = fake_windows(n_sub=2)
    pw = phase3.pair_windows(win, "primary", "A", 80, 500)
    rec = phase3.recording_table(pw, "FAA", False, "unflagged")
    one = pw[(pw.recording == "sub-01_music") & ~pw.flagged]
    assert rec.set_index("recording").loc["sub-01_music", "n_windows"] == len(one) == 19
    r = np.corrcoef(one.FAA, one.FAA__tgt)[0, 1]
    assert rec.set_index("recording").loc["sub-01_music", "r_win"] == pytest.approx(r)
    allw = phase3.recording_table(pw, "FAA", False, "all")
    assert allw.n_windows.iloc[0] == 20


def test_analyse_classifies_known_behaviour():
    win = fake_windows()
    t = phase3.analyse(win, CFG, P3, n_boot=0)
    s = t["summary"]
    prim = s[s.analysis_set == "primary"].set_index(["track", "fs", "feature"])
    assert prim.loc[("A", 128, "alpha"), "class"] == "stable"
    assert prim.loc[("A", 128, "theta"), "class"] == "changed"
    assert prim.loc[("A", 128, "theta"), "rel_change_pct"] == pytest.approx(30.0)
    assert prim.loc[("A", 80, "FAA"), "class"] == "degraded"
    assert prim.loc[("A", 80, "gamma"), "class"] == "unavailable"
    assert np.isnan(prim.loc[("A", 80, "gamma"), "pearson"])          # nothing filled
    assert prim.loc[("B", 242, "gamma"), "class"] == "unavailable"
    assert prim.loc[("A", 128, "alpha"), "n_participants"] == 6
    assert set(t["participants"].participant) == {f"sub-{i:02d}" for i in range(1, 7)}
    assert set(t["by_condition"].task) == {"eyesclosed", "music", "eyesopen"}
    stab = phase3.stability_table(s)
    assert {"res_theta", "rTR_alpha"} <= set(stab.feature)
    # eyes open is a separate set and never mixed with the primary group
    eo = s[s.analysis_set == "eyes_open"]
    assert (eo.group == "eyes_open_possible_ica").all() and eo.n_recordings.dropna().max() == 6


def test_sensitivity_lists_changed_cells():
    summ = pd.DataFrame([
        {"analysis_set": "primary", "track": "A", "fs": 80, "feature": "x", "class": "stable", "class_reason": ""},
        {"analysis_set": "no_notch", "track": "A", "fs": 80, "feature": "x", "class": "changed", "class_reason": "b"},
        {"analysis_set": "primary", "track": "A", "fs": 80, "feature": "y", "class": "stable", "class_reason": ""},
        {"analysis_set": "no_notch", "track": "A", "fs": 80, "feature": "y", "class": "stable", "class_reason": ""}])
    sc = phase3.sensitivity_changes(summ)
    body = sc[sc.feature != "(summary)"]
    assert body.feature.tolist() == ["x"]
    assert sc[sc.feature == "(summary)"].class_sensitivity.iloc[0] == "1 differ"


def test_retest_tables():
    win1 = fake_windows(n_sub=4, seed=1)
    winr = fake_windows(n_sub=4, seed=2)
    winr = winr[(winr.variant == "primary") & (winr.fs == 500)].assign(session="ses-session2")
    t = phase3.analyse(win1, CFG, P3, n_boot=0)
    rt, cmp = phase3.retest_tables(win1, winr, t["summary"], t["recordings"], P3)
    assert set(rt.session) == {"ses-session2"} and rt.participant.nunique() == 4
    alpha = cmp[(cmp.track == "A") & (cmp.fs == 128) & (cmp.feature == "alpha")
                & (cmp.group == "eyes_closed_and_tasks")].iloc[0]
    assert alpha.ratio_rec == pytest.approx(0.0) and alpha.vs_retest == "well_below"
    gam = cmp[(cmp.track == "A") & (cmp.fs == 80) & (cmp.feature == "gamma")].iloc[0]
    assert gam["class"] == "unavailable" and np.isnan(gam.get("ratio_rec", np.nan))


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def test_peak_metrics_find_30hz_tone():
    fs = 500
    rng = np.random.default_rng(4)
    t = np.arange(120 * fs) / fs
    noise = rng.normal(scale=5, size=(2, len(t)))
    x = noise + np.array([[3.0], [0.0]]) * np.sin(2 * np.pi * 30.25 * t)
    rows = phase3.peak_metrics(x, fs, P3["peak"], CFG["bands_hz"])
    assert rows[0]["peak_hz"] == pytest.approx(30.25)
    assert rows[0]["prominence_db"] > 10 and rows[1]["prominence_db"] < 6
    assert rows[0]["excess_share_gamma_pct"] > 0 and rows[0]["excess_share_high_beta_pct"] > 0


def test_no_notch_variant_only_drops_the_notch():
    fs = 500
    t = np.arange(60 * fs) / fs
    x = np.vstack([np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)] * 2)
    a = pp.condition(x, fs, phase3.variant_cfg(CFG, "primary"), "A")
    b = pp.condition(x, fs, phase3.variant_cfg(CFG, "no_notch"), "A")
    amp = lambda y, f: np.abs(np.fft.rfft(y[0, 5000:-5000]))[int(f * (len(y[0]) - 10000) / fs)]
    assert amp(a, 50) < 0.01 * amp(b, 50)
    assert amp(a, 10) == pytest.approx(amp(b, 10), rel=0.01)
    assert "enabled" not in CFG["conditioning"]["notch"]       # shared config not mutated


# ---------------------------------------------------------------------------
# End to end on the synthetic dataset
# ---------------------------------------------------------------------------

def test_phase3_end_to_end(tmp_path):
    from synthetic import SyntheticDataset
    from test_phase1 import make_project
    subjects = ["sub-01", "sub-02", "sub-03"]
    ds = SyntheticDataset(tmp_path, subjects, seconds=30, eyesopen_removed=0)
    paths, cfg = make_project(tmp_path, ds, subjects)
    for name in ("preprocessing.yaml", "phase1_flagged_channels.csv", "phase3.yaml"):
        shutil.copy(ROOT / "configs" / name, paths.configs / name)
    # Synthetic signals are larger than real EEG: relax the amplitude flag so recordings are
    # retained, except one recording that the test excludes through the frozen decisions.
    pc = yaml.safe_load((paths.configs / "preprocessing.yaml").read_text())
    pc["window_qc"]["ptp_uv"] = 1e9
    (paths.configs / "preprocessing.yaml").write_text(yaml.safe_dump(pc))
    phase1.run_pipeline(phase1.start_run(paths, cfg, origin="test"), fetch=ds.fetch)
    cfg_all = load_all(paths)
    cfg_all["preprocessing"] = phase2.load_cfg(paths)
    run2 = phase2.start_run(paths, cfg_all, origin="test")
    phase2.run_pipeline(run2, make_figures=False)
    shutil.copy(run2.out / "qc" / "recording_decisions.csv", paths.configs / "phase2_recording_decisions.csv")
    cfg_all["phase3"] = phase3.load_p3(paths)
    run = phase3.start_run(paths, cfg_all, origin="test")
    report = phase3.run_pipeline(run, retest=False, n_boot=20)
    assert run.steps == {"reverify": "ok", "qc": "ok", "extract": "ok", "peak": "ok",
                         "analysis": "ok", "figures": "ok"}, run.steps
    text = report.read_text()
    assert "COMPLETE" in text and "Classification matrices" in text
    a = run.out / "analysis"
    for f in ("feature_comparison_primary.csv", "participant_summary.csv", "feature_stability_availability.csv",
              "sensitivity_class_changes.csv", "notch_effect.csv", "feature_comparison_by_condition.csv"):
        assert (a / f).exists(), f
    figs = {p.name for p in (run.out / "figures").glob("*.png")}
    assert {"fig01_feature_availability.png", "fig02_stability_eyes_closed_tasks.png",
            "fig07a_bland_altman_spectral_trackA.png"} <= figs, figs
    assert not (run.out / "errors.jsonl").exists()
    # Phase 1 and Phase 2 results untouched by Phase 3
    assert (paths.root / "results" / "phase2" / "runs" / run2.run_id).exists()
    # A changed frozen decision must stop the run
    dec = pd.read_csv(paths.configs / "phase2_recording_decisions.csv")
    dec.loc[0, "decision"] = "exclude"
    dec.to_csv(paths.configs / "phase2_recording_decisions.csv", index=False)
    run_b = phase3.start_run(paths, cfg_all, origin="test")
    phase3.run_pipeline(run_b, retest=False, n_boot=0, make_figures=False)
    assert run_b.steps["qc"].startswith("failed") and run_b.steps["extract"].startswith("skipped")
