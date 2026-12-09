"""Phase 1 code tests on synthetic data.

Run from the project root:  python -m pytest -q tests/

These tests check the code. They say nothing about ds004148 itself, except
test_approved_pilot_manifest, which checks the frozen v1.0.1 manifest shipped
in configs/ (metadata only).
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calmsync_sr import environment, headers, openneuro, phase1, validation  # noqa: E402
from calmsync_sr.config import load_all, project_paths  # noqa: E402
from synthetic import (CHANNELS, FS, TASKS, SyntheticDataset, fcz_referenced,  # noqa: E402
                       remove_components, write_bv)

THR = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text(encoding="utf-8"))["validation"]


def validate(tmp: Path, name: str, x: np.ndarray) -> dict:
    vhdr = write_bv(tmp, f"{name}_eeg", x)
    side = {"RecordingDuration": x.shape[1] / FS, "SamplingFrequency": FS, "EEGReference": "FCz"}
    s, _, _ = validation.validate_recording(vhdr, side, pd.DataFrame({"name": CHANNELS}), None,
                                            {"sampling_frequency_hz": FS, "eeg_channel_count": 61}, THR)
    return s


# ---------------------------------------------------------------------------
# Configuration and frozen manifest
# ---------------------------------------------------------------------------

def test_study_window_arithmetic():
    st = yaml.safe_load((ROOT / "configs" / "study.yaml").read_text(encoding="utf-8"))
    for fs, n in st["window_samples"].items():
        assert n == round(st["study"]["window_s"] * fs)
        assert st["nyquist_hz"][fs] == fs / 2
    assert st["sampling_rates_hz"]["original"] == 500
    assert st["sampling_rates_hz"]["targets"] == [242, 128, 100, 80]


def test_approved_pilot_manifest():
    cfg = load_all(project_paths(ROOT))
    assert phase1.expected_counts(cfg["pilot"]) == (phase1.APPROVED_PILOT_RECORDINGS,
                                                    phase1.APPROVED_PILOT_FILES) == (50, 315)
    m = pd.read_csv(ROOT / "configs" / "pilot_manifest_v1.0.1.csv", dtype=str)
    assert len(m) == 315
    counts = m.groupby(["kind", "source"]).size().to_dict()
    assert counts == {("channels.tsv", "git"): 50, ("eeg.eeg", "annex"): 50,
                      ("eeg.json", "git"): 50, ("eeg.vhdr", "annex"): 50,
                      ("eeg.vmrk", "annex"): 50, ("electrodes.tsv", "git"): 10,
                      ("events.tsv", "git"): 50, ("top_level", "git"): 5}
    rec = m[m.task.notna()]
    assert sorted(rec.subject.unique()) == [f"sub-{i:02d}" for i in range(1, 11)]
    assert set(m.session.dropna()) == {"ses-session1"}
    assert rec.groupby("task").size().to_dict() == {t: 60 for t in TASKS}
    assert not m.rel_path.str.contains("derivatives|ses-session2|ses-session3|sub-28|sub-60").any()
    assert set(m.loc[m.kind == "eeg.eeg", "size"]) == {"36600000"}
    assert m.loc[m.source == "git", "git_blob"].str.fullmatch(r"[0-9a-f]{40}").all()
    assert m.md5.str.fullmatch(r"[0-9a-f]{32}").all()


# ---------------------------------------------------------------------------
# Hashing and copying
# ---------------------------------------------------------------------------

def test_git_blob_sha1_matches_git(tmp_path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"hello\nworld\n")
    expected = subprocess.run(["git", "hash-object", str(p)], capture_output=True, text=True,
                              check=True).stdout.strip()
    assert openneuro.git_blob_sha1(p) == expected


def test_copy_replaces_invalid_existing_file(tmp_path):
    scratch, raw = tmp_path / "scratch", tmp_path / "raw"
    (scratch / "a").mkdir(parents=True)
    good = b"correct content"
    (scratch / "a" / "f.eeg").write_bytes(good)
    (raw / "a").mkdir(parents=True)
    bad = raw / "a" / "f.eeg"
    bad.write_bytes(b"truncated")
    bad.chmod(stat.S_IRUSR)  # read-only leftover from an interrupted run
    man = pd.DataFrame([{"rel_path": "a/f.eeg", "kind": "eeg.eeg", "size": len(good),
                         "md5": openneuro.hashlib.md5(good).hexdigest(), "source": "annex",
                         "git_blob": ""}])
    acq = pd.DataFrame([{"rel_path": "a/f.eeg", "verified": True}])
    cp = openneuro.copy_verified(man, acq, scratch, raw)
    assert cp.action[0] == "replaced_invalid_existing"
    assert bool(cp.final_verified[0]) and bad.read_bytes() == good
    # Second pass keeps the now-valid file.
    assert openneuro.copy_verified(man, acq, scratch, raw).action[0] == "kept_existing_verified"
    # An unverified source is never copied.
    acq2 = pd.DataFrame([{"rel_path": "a/f.eeg", "verified": False}])
    bad.chmod(stat.S_IRUSR | stat.S_IWUSR)
    bad.write_bytes(b"corrupted again")
    cp3 = openneuro.copy_verified(man, acq2, scratch, raw)
    assert cp3.action[0] == "existing_invalid_source_unverified" and not cp3.final_verified[0]


# ---------------------------------------------------------------------------
# Signal diagnostics with known answers
# ---------------------------------------------------------------------------

def test_reference_and_rank_known_answers(tmp_path):
    x = fcz_referenced(20, seed=1)
    s = validate(tmp_path, "fcz", x)
    assert s["structurally_valid"] and s["has_Fp1"] and s["has_Fp2"] and not s["has_FCz_channel"]
    assert s["candidate_rank_deficit"] == 0
    assert s["common_mode_ratio"] > 0.2 and s["fcz_distance_spearman"] > 0.3

    avg = x - x.mean(axis=0, keepdims=True)
    s = validate(tmp_path, "avg", avg)
    assert s["candidate_rank_deficit"] == 1 and s["common_mode_ratio"] < 1e-3

    s = validate(tmp_path, "ica", remove_components(x, [3, 10]))
    assert s["candidate_rank_deficit"] == 2

    # A non-ICA cause: one channel replaced by a weighted mean of its neighbours (interpolation).
    interp = x.copy()
    interp[CHANNELS.index("Cz")] = x[[CHANNELS.index(c) for c in ("C1", "C2", "FC1", "CPz")]].mean(axis=0)
    s = validate(tmp_path, "interp", interp)
    assert s["candidate_rank_deficit"] == 1


def test_gap_method_survives_dc_offsets_where_fixed_threshold_fails(tmp_path):
    rng = np.random.default_rng(3)
    x = remove_components(fcz_referenced(20, seed=2), [4, 9])
    # DC offsets of up to 200 mV (possible with DC-coupled amplifiers), stored as float32.
    # Float32 rounding of the offset leaves removed dimensions far above 1e-6 of the
    # largest singular value, but still far below real EEG dimensions.
    x = x + rng.uniform(-2e5, 2e5, size=(x.shape[0], 1))
    s = validate(tmp_path, "dc", x)
    assert s["candidate_rank_deficit"] == 2
    assert s["fixed_threshold_rank_deficit"] == 0  # the fixed rule misses both


def test_flat_and_identical_runs(tmp_path):
    x = fcz_referenced(10, seed=4)
    x[5] = 0.0
    x[7, 1000:1100] = 50.0
    raw = validation.load_raw(write_bv(tmp_path, "flags_eeg", x))
    st = validation.channel_stats(raw.get_data() * 1e6, raw.ch_names, THR)
    assert st.loc[5, "flag_flat"] and st.loc[5, "flag_identical_run"]
    assert st.loc[7, "flag_identical_run"] and not st.loc[7, "flag_flat"]
    assert not st.drop(index=[5, 7])[["flag_flat", "flag_identical_run"]].any().any()


def test_participant_rank_table():
    df = pd.DataFrame([{"subject": "s1", "task": t, "candidate_rank_deficit": 2 if t == "eyesopen" else 0}
                       for t in TASKS] + [{"subject": "s2", "task": t, "candidate_rank_deficit": 1}
                                          for t in TASKS])
    tab = validation.participant_rank_table(df).set_index("subject")
    assert bool(tab.loc["s1", "eyesopen_exceeds_all_others"]) and tab.loc["s1", "eyesopen_minus_others_median"] == 2
    assert not bool(tab.loc["s2", "eyesopen_exceeds_all_others"])


# ---------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------

RECORDER_HEADER = """Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
Codepage=UTF-8
DataFile=x_eeg.eeg
MarkerFile=x_eeg.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels=2
SamplingInterval=2000
[Binary Infos]
BinaryFormat=INT_16
[Channel Infos]
Ch1=Fp1,,0.1,µV
Ch2=Fp2,,0.1,µV
[Comment]
A m p l i f i e r  S e t u p
============================
Number of channels: 2
Sampling Rate [Hz]: 500

Channels
--------
#     Name      Phys. Chn.    Resolution / Unit   Low Cutoff [{unit}]   High Cutoff [Hz]   Notch [Hz]
1     Fp1         1                0.1 µV             {low}               1000              Off
2     Fp2         2                0.1 µV             {low}               1000              Off

S o f t w a r e  F i l t e r s
==============================
Disabled

I m p e d a n c e   [ k O h m ]
Fp1:   3
"""


@pytest.mark.parametrize("unit,low,expected_hz", [("s", "10", 1 / (2 * np.pi * 10)), ("Hz", "0.1", 0.1)])
def test_amplifier_table_units(tmp_path, unit, low, expected_hz):
    p = tmp_path / "x_eeg.vhdr"
    p.write_text(RECORDER_HEADER.format(unit=unit, low=low), encoding="utf-8")
    (tmp_path / "x_eeg.eeg").write_bytes(b"")
    (tmp_path / "x_eeg.vmrk").write_text("[Common Infos]\nDataFile=x_eeg.eeg\n", encoding="utf-8")
    h = headers.parse_vhdr(p)
    amp = h["amplifier_table"]
    assert h["amplifier_table_found"] and len(amp) == 2
    assert amp.low_cutoff_unit[0] == unit and abs(amp.highpass_hz[0] - expected_hz) < 1e-12
    assert h["software_filter_block_text"] == "Disabled"  # impedance block not included
    assert headers.filter_documentation(h)["hardware_filters"] == "documented_in_header"
    ptr = headers.check_pointers(p, h, "x")
    assert ptr["data_file_pointer_ok"] and ptr["marker_file_pointer_ok"] and ptr["vmrk_points_to_same_data"]


def test_header_without_filter_information(tmp_path):
    vhdr = write_bv(tmp_path, "y_eeg", fcz_referenced(2))
    h = headers.parse_vhdr(vhdr)
    assert not h["amplifier_table_found"] and h["number_of_channels"] == 61
    doc = headers.filter_documentation(h)
    assert doc == {"hardware_filters": "not_documented_in_header",
                   "software_filters": "not_documented_in_header"}
    s, _, _ = validation.validate_recording(vhdr, {"RecordingDuration": 2, "SamplingFrequency": FS},
                                            pd.DataFrame({"name": CHANNELS}), None,
                                            {"sampling_frequency_hz": FS, "eeg_channel_count": 61}, THR)
    assert s["mne_filter_values_source"].startswith("MNE software defaults")


def test_unit_field_empty_is_reported_as_default(tmp_path):
    p = tmp_path / "z_eeg.vhdr"
    p.write_text(RECORDER_HEADER.format(unit="s", low="10").replace(",0.1,µV", ",1"), encoding="utf-8")
    h = headers.parse_vhdr(p)
    assert h["channel_units_interpreted"] == ["not stated (BrainVision default: µV)"]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def test_restart_required_detects_stale_module(monkeypatch):
    fake = types.ModuleType("fake_pytest_module")
    fake.__version__ = "0.0.0"
    monkeypatch.setitem(sys.modules, "fake_pytest_module", fake)
    monkeypatch.setattr(environment, "RESTART_SENSITIVE", {"pytest": "fake_pytest_module"})
    assert environment.restart_required() and "pytest" in environment.restart_required()[0]


# ---------------------------------------------------------------------------
# End to end on a synthetic mirror
# ---------------------------------------------------------------------------

def make_project(tmp: Path, ds: SyntheticDataset, subjects: list[str]):
    root = tmp / "project"
    shutil.copytree(ROOT / "configs", root / "configs")
    (root / "PACKAGE_VERSION").write_text("test\n")
    dcfg = yaml.safe_load((root / "configs" / "dataset.yaml").read_text())
    dcfg["sources"].update(metadata_mirror=ds.url, metadata_mirror_commit=ds.commit,
                           file_base_url="https://example.invalid/synthetic-s3")
    dcfg["expected"]["recording_duration_s"] = 20
    (root / "configs" / "dataset.yaml").write_text(yaml.safe_dump(dcfg))
    pcfg = yaml.safe_load((root / "configs" / "pilot.yaml").read_text())
    pcfg["pilot"]["subjects"] = subjects
    pcfg["download"].update(scratch_dir=str(tmp / "scratch"), mirror_dir=str(tmp / "mirror"))
    (root / "configs" / "pilot.yaml").write_text(yaml.safe_dump(pcfg))
    paths = project_paths(root)
    cfg = load_all(paths)
    # Freeze the manifest exactly as shipped for the real dataset.
    mirror = openneuro.clone_metadata_mirror(ds.url, "1.0.1", ds.commit, tmp / "freeze_mirror")
    man = openneuro.pilot_manifest(openneuro.build_file_index(mirror), cfg["pilot"])
    man.to_csv(paths.configs / phase1.FROZEN_MANIFEST, index=False)
    return paths, cfg


def test_end_to_end_with_failures(tmp_path):
    subjects = ["sub-01", "sub-02"]
    ds = SyntheticDataset(tmp_path, subjects, bad_pointer={"sub-01_ses-session1_task-memory"})
    paths, cfg = make_project(tmp_path, ds, subjects)
    # Corrupt object on the "S3" side for one recording.
    bad_rel = "sub-02/ses-session1/eeg/sub-02_ses-session1_task-music_eeg.eeg"
    ds.served[bad_rel] = ds.served[bad_rel][:-100]
    # A stale report from an earlier run must not survive.
    paths.ensure()
    (paths.results_phase1 / "phase1_report.md").write_text("# OLD REPORT\n")

    run = phase1.start_run(paths, cfg, origin="test")
    assert "IN PROGRESS" in (paths.results_phase1 / "phase1_report.md").read_text()
    report = phase1.run_pipeline(run, fetch=ds.fetch)

    # Git-stored files never come from the (stale) S3 copy.
    assert ds.fetched and all(r.endswith((".vhdr", ".vmrk", ".eeg")) for r in ds.fetched)
    assert json.loads((paths.raw / "dataset_description.json").read_text())["DatasetDOI"].endswith("v1.0.1")

    text = report.read_text()
    latest = (paths.results_phase1 / "phase1_report.md").read_text()
    assert latest == text and "OLD REPORT" not in latest and "IN PROGRESS" not in latest
    assert "COMPLETE_WITH_FAILURES" in text
    assert run.steps == {k: "ok" for k in ("environment", "metadata", "acquisition", "reverify",
                                           "headers", "signals")}
    status = pd.read_csv(run.out / "recording_status.csv").set_index(["subject", "task"])
    assert len(status) == 10
    assert not status.loc[("sub-02", "music"), "complete"]
    assert status.loc[("sub-02", "music"), "signal_status"] == "skipped"
    assert status.loc[("sub-01", "memory"), "signal_status"] == "error"
    ok = status.drop(index=[("sub-02", "music"), ("sub-01", "memory")])
    assert ok.structurally_valid.astype(bool).all()
    errors = [json.loads(line) for line in (run.out / "errors.jsonl").read_text().splitlines()]
    items = {e["item"] for e in errors}
    assert bad_rel in items and "sub-01/memory" in items
    # Raw folder holds only verified files; the corrupt object was never copied there.
    assert not (paths.raw / bad_rel).exists()
    # Rank: the synthetic eyes-open files had 2 components removed, other conditions none.
    part = pd.read_csv(run.out / "signals" / "rank_by_participant.csv").set_index("subject")
    assert (part.eyesopen == 2).all() and part.eyesopen_exceeds_all_others.all()
    for needed in ("## 2. Data acquisition", "## 5. Header validation", "Filter documentation",
                   "acquisition filters are UNKNOWN", "## 6. Signal diagnostics", "Rank diagnostics",
                   "## 7. Synthetic code tests", "## 8. Known dataset limitations",
                   "## 9. Unresolved questions", "Real data vs code tests"):
        assert needed in text, needed


def test_frozen_manifest_mismatch_stops_before_download(tmp_path):
    subjects = ["sub-01"]
    ds = SyntheticDataset(tmp_path, subjects, eyesopen_removed=0)
    paths, cfg = make_project(tmp_path, ds, subjects)
    frozen = pd.read_csv(paths.configs / phase1.FROZEN_MANIFEST, dtype=str)
    frozen.loc[3, "md5"] = "0" * 32
    frozen.to_csv(paths.configs / phase1.FROZEN_MANIFEST, index=False)
    run = phase1.start_run(paths, cfg, origin="test")
    report = phase1.run_pipeline(run, fetch=ds.fetch)
    assert run.steps["metadata"].startswith("failed")
    assert run.steps["acquisition"].startswith("skipped")
    assert ds.fetched == [] and not any(paths.raw.rglob("*.eeg"))
    assert "INCOMPLETE" in report.read_text()


def test_rerun_keeps_verified_raw_files(tmp_path):
    subjects = ["sub-01"]
    ds = SyntheticDataset(tmp_path, subjects, eyesopen_removed=0)
    paths, cfg = make_project(tmp_path, ds, subjects)
    phase1.run_pipeline(phase1.start_run(paths, cfg, origin="test"), fetch=ds.fetch)
    import time
    time.sleep(1.1)  # run ids have one-second resolution
    run = phase1.start_run(paths, cfg, origin="test")
    phase1.run_pipeline(run, fetch=ds.fetch)
    cp = pd.read_csv(run.out / "acquisition" / "raw_copy.csv")
    assert set(cp.action) == {"kept_existing_verified"}
    assert "COMPLETE" in (run.out / "phase1_report.md").read_text()
