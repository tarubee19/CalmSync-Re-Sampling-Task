"""Phase 4 tests: the independent re-implementations used for final validation, and (when the
Phase 3 run folder is present) the full validation of the real Phase 3 outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calmsync_sr import features, phase4  # noqa: E402

EXP = ROOT / "experiments" / "experiment-01-openeuro-ds004148-feature-analysis"
RUN = EXP / "results" / "runs" / "20261209T064627Z"


def test_catalogue_matches_feature_code():
    keys = [c[0] for c in phase4.CATALOGUE]
    assert keys[:34] == [f[0] for f in features.FEATURES]
    assert keys[34:] == list(features.SESSION_LEVEL_UNAVAILABLE)


@pytest.mark.parametrize("feature,track,fs,expected", [
    ("gamma", "A", 128, "ok"), ("gamma", "A", 100, "attenuated_near_nyquist"),
    ("gamma", "A", 80, "unavailable_above_nyquist"), ("gamma", "B", 242, "not_defined_in_track"),
    ("beta", "A", 80, "ok"), ("MWI", "A", 80, "unavailable_above_nyquist"), ("MWI", "B", 80, "ok"),
    ("rms_avg", "A", 100, "bandwidth_reduced"), ("rms_avg", "A", 128, "ok"), ("rms_avg", "B", 80, "ok"),
    ("wavelet_entropy_avg", "A", 500, "level_mapping_differs"), ("wavelet_entropy_avg", "B", 80, "ok"),
    ("res_theta", "A", 500, "unavailable_no_post_task_rest")])
def test_expected_availability(feature, track, fs, expected):
    assert phase4.expected_availability(feature, track, fs) == expected


def test_classify_rule():
    assert phase4.classify(0.99, 0.99, 0.99, 0.1, 0.01) == "stable"
    assert phase4.classify(0.99, 0.99, 0.99, 0.1, 0.08) == "changed"
    assert phase4.classify(0.92, 0.99, 0.99, 0.1, None) == "changed"
    assert phase4.classify(0.89, 0.99, 0.99, 0.1, None) == "degraded"
    assert phase4.classify(0.99, 0.99, 0.70, 0.0, 0.0) == "degraded"


def test_recompute_cell_known_values():
    g = pd.DataFrame({"participant": list("abcde"), "n_windows": 10, "r_win": 0.95,
                      "ref": [1.0, 2, 3, 4, 5]})
    g["tgt"] = g.ref * 1.1
    c = phase4.recompute_cell(g, "alpha")
    assert c["rel_change_pct"] == pytest.approx(10.0)
    assert c["bias"] == pytest.approx(np.log(1.1)) and c["pearson"] == pytest.approx(1.0)
    assert c["n_windows"] == 50 and c["n_participants"] == 5


def test_direction_labels():
    mk = lambda cls, rel, bias=0.0, sb=0.0: {"class": cls, "rel_change_pct": rel, "bias": bias, "std_bias": sb}  # noqa: E731
    assert phase4.direction("alpha", [mk("stable", 0.1)] * 4) == "approximately unchanged"
    assert phase4.direction("gamma", [mk("stable", 0.05), mk("stable", 0.05), mk("stable", -3.1),
                                      mk("unavailable", np.nan)]) == "decreased at 100 Hz"
    assert phase4.direction("hjorth_complexity_avg", [mk("changed", -2.0)] * 4) == "decreased"
    assert phase4.direction("res_theta", [None] * 4) == "not computable"


def test_haar_levels():
    h = phase4.haar_levels().set_index("fs")
    assert h.loc[500, "A4_hz"] == "0–15.6" and h.loc[80, "D1_hz"] == "20.0–40.0"


def test_number_claims():
    c = phase4.number_claims("gamma is 3.1 % lower", [("g", -3.11, "−3.1", 0.05, "3.1 % lower"),
                                                       ("x", 1.0, "2.0", 0.1, "missing")])
    assert c.result.tolist() == ["PASS", "FAIL"]


@pytest.mark.skipif(not (RUN / "analysis" / "feature_comparison_all_sets.csv").exists(),
                    reason="Phase 3 run outputs not present")
def test_real_phase3_outputs_validate():
    d = phase4.load_run(RUN)
    v = phase4.validate(d)
    assert (v.result == "PASS").all(), v[v.result != "PASS"]
    t = phase4.final_tables(d)
    assert len(t["final"]) == 2 * len(phase4.CATALOGUE)
    un = t["final"][t["final"].status_80 == "unavailable"]
    assert un.filter(like="pearson_80").isna().all().all()     # nothing filled
    claims = phase4.phase3_report_claims(d, (RUN / "analysis_summary.md").read_text(encoding="utf-8"))
    assert (claims.result == "PASS").all(), claims[claims.result != "PASS"]
    rep = EXP / "report.md"
    if rep.exists():
        fc = phase4.final_report_claims(d, rep.read_text(encoding="utf-8"))
        assert (fc.result == "PASS").all(), fc[fc.result != "PASS"]
